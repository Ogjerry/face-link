
### Instant NGP / Mip-NeRF 360 Stream Topology

```mermaid
graph TD
    classDef cpu fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#0D47A1,font-weight:bold;
    classDef copyStream fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#1B5E20,font-weight:bold;
    classDef compStream fill:#FFF3E0,stroke:#EF6C00,stroke-width:2px,color:#E65100,font-weight:bold;
    classDef sync fill:#FFEBEE,stroke:#C62828,stroke-width:2px,color:#B71C1C,stroke-dasharray: 5 5,font-weight:bold;

    subgraph CPU [Host Thread]
        direction TB
        START[Start Step N]:::cpu
        PREP[dataset_loader.get_next_batch<br/>Prep Batch N]:::cpu
        SYNC[if step % 10 == 0:<br/>cudaEventSynchronize]:::sync
    end

    subgraph COPY [copy_streams]
        direction TB
        H2D[cudaMemcpyAsync H2D<br/>Batch N 'current_buff_idx']:::copyStream
        BOUNDS[calculate_ray_bounds<br/>Batch N]:::copyStream
        REC_READY[cudaEventRecord<br/>data_ready_events]:::sync
        
        WAIT_COMP[cudaStreamWaitEvent<br/>compute_done_events N-1]:::sync
        D2H[cudaMemcpyAsync D2H<br/>Logging Data N-1]:::copyStream
        REC_LOG[cudaEventRecord<br/>log_data_copied_event]:::sync
    end

    subgraph COMPUTE [compute_streams]
        direction TB
        WAIT_READY[cudaStreamWaitEvent<br/>data_ready_events N-1]:::sync
        FWD[render_forward<br/>Batch N-1 'prev_buff_idx']:::compStream
        LOSS[calculate_loss_kernel_mse]:::compStream
        BWD[render_backward<br/>Batch N-1]:::compStream
        REC_COMP[cudaEventRecord<br/>compute_done_events]:::sync
        NCCL[ncclAllReduce Gradients]:::compStream
        CLIP[clip_gradients_by_global_norm]:::compStream
        OPT[adam_update]:::compStream
    end

    START --> PREP
    PREP -->|Dispatched to Copy Stream| H2D
    H2D --> BOUNDS --> REC_READY

    REC_READY -.->|Unblocks Compute| WAIT_READY
    WAIT_READY --> FWD --> LOSS --> BWD --> REC_COMP --> NCCL --> CLIP --> OPT

    REC_COMP -.->|Unblocks Copy| WAIT_COMP
    WAIT_COMP --> D2H --> REC_LOG

    REC_LOG -.->|CPU Waits Every 10 Steps| SYNC

```


[CPU THREAD] --- (Manages execution, queues kernels) ----------------------------------->

[STREAM 0]       (Default Stream - AVOID USING. Forces global synchronization)

[STREAM A]       (Memory Transfer Stream)
                      └─ async cudaMemcpy (Ray Origins/Dirs) H2D
                      └─ async cudaMemcpy (Ground Truth Colors) H2D

[STREAM B]       (Compute Stream - The Heavy Lifter)
                      ├─ WAIT for Stream A (cudaStreamWaitEvent)
                      ├─ Kernel: Ray Generation / Bounding Box Intersection
                      ├─ Kernel: Generate Coarse Samples
                      ├─ MLP Forward: Proposal Network (cuBLAS bound to Stream B)
                      ├─ Kernel: Prefix Sums / CDF Generation (Thrust/Custom)
                      ├─ Kernel: Stream Compaction (Pack fine samples tightly)
                      ├─ MLP Forward: Main Network (cuBLAS bound to Stream B)
                      ├─ Kernel: Volume Rendering Integration (Color Compositing)
                      ├─ Kernel: Compute MSE Loss & Initial Gradients
                      ├─ MLP Backward: Main Network
                      ├─ Kernel: Hash Grid atomicAdd gradients
                      ├─ Kernel: WDL Distillation (Proposal Loss)
                      ├─ MLP Backward: Proposal Network
                      └─ Kernel: Adam Optimizer Step

[STREAM C]       (Async Logging/Diagnostic Stream - Optional)
                      └─ async cudaMemcpy (Loss value) D2H
                      └─ async cudaMemcpy (EMA / Norm stats) D2H

