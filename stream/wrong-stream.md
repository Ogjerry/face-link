```mermaid


graph TD
    %% Custom Styles for High Contrast and Readability
    classDef cpuNode fill:#f8f9fa,stroke:#343a40,stroke-width:2px,color:#212529,font-weight:bold;
    classDef gpuNode fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d47a1,font-weight:bold;
    classDef bottleneck fill:#ffebee,stroke:#c62828,stroke-width:2px,color:#b71c1c,font-weight:bold;
    classDef highlight fill:#fff3e0,stroke:#ef6c00,stroke-width:2px,color:#e65100,font-weight:bold;

    subgraph Host [CPU Main Thread]
        direction TB
        PREP[CPU: Generate Rays & Prep Batch]:::cpuNode
        SYNC[cudaStreamSynchronize<br>End of Step]:::bottleneck
        DIAG[Synchronous cudaMemcpy D2H<br>Every 10 Steps]:::bottleneck
    end

    subgraph Device [GPU: compute_streams]
        direction TB
        H2D[cudaMemcpyAsync H2D<br>Origins, Dirs, Colors]:::gpuNode
        
        subgraph Forward_Pass [render_forward]
            direction TB
            COARSE[Coarse Sample Gen]:::gpuNode
            PROP[Proposal FWD]:::gpuNode
            FINE[Fine Sample Gen & Sort]:::gpuNode
            MAIN[Main MLP FWD]:::gpuNode
        end
        
        DISTORT[distortion_loss_fwd_kernel]:::gpuNode
        
        subgraph Backward_Pass [render_backward]
            direction TB
            MAIN_BWD[Main MLP BWD]:::gpuNode
            HASH_GRAD[accumulate_hash_gradients]:::gpuNode
            DISTILL[Proposal Distillation Kernel]:::highlight
            PROP_BWD[Proposal MLP BWD]:::gpuNode
        end
        
        NCCL[ncclAllReduce <br> Multi-GPU Sync]:::gpuNode
        ADAM[Adam Updates]:::gpuNode
    end

    %% Execution Flow
    PREP -->|Pushed to same compute stream| H2D
    H2D --> COARSE --> PROP --> FINE --> MAIN
    MAIN --> DISTORT
    DISTORT --> MAIN_BWD --> HASH_GRAD --> DISTILL --> PROP_BWD
    PROP_BWD --> NCCL --> ADAM
    
    ADAM -->|CPU blocks waiting for GPU| SYNC
    SYNC -->|If step % 10 == 0| DIAG
    DIAG -.->|Pipeline Stall| PREP


```