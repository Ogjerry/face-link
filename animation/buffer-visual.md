```mermaid
graph TD
    classDef workspace fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d47a1
    classDef mlp fill:#fff3e0,stroke:#ef6c00,stroke-width:2px,color:#e65100
    classDef hash fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20

    subgraph RendererWorkspace ["RendererWorkspace (max_samples = batch * (coarse+fine))"]
        direction TB
        SAMP[d_all_sample_positions<br/>d_ray_indices<br/>d_all_sample_ts]:::workspace
        FEAT[d_all_hash_features<br/>d_all_sh_features]:::workspace
        RAW[d_all_raw_densities<br/>d_all_raw_colors]:::workspace
        SORT[d_final_sorted_TPairs]:::workspace
        
        subgraph Proposal_Alias ["Proposal Alias (Reuses Main Buffers)"]
            PROP_FEAT[d_proposal_hash_features]:::workspace
            PROP_DENS[d_proposal_densities]:::workspace
        end
        
        GRAD[dL_d_color<br/>dL_d_density<br/>dL_d_hash_features]:::workspace
    end

    subgraph Neural_Networks ["MLP & ProposalNetwork"]
        direction TB
        MAIN_W[m_weights_master<br/>m_weights_grad]:::mlp
        MAIN_A[d_hidden1<br/>d_density_out_full<br/>d_color_hidden1/2]:::mlp
        PROP_W[Proposal: m_weights1/2]:::mlp
    end

    subgraph Hash_Tables ["DeviceHashTableAccessor"]
        direction TB
        MAIN_H[Main Hash: entries<br/>sum_grad]:::hash
        PROP_H[Proposal Hash: entries<br/>sum_grad]:::hash
    end

    %% Data Flow
    SAMP -->|Encoded by| MAIN_H
    MAIN_H -->|Writes to| FEAT
    FEAT -->|Input to| MAIN_A
    MAIN_A -->|Outputs to| RAW
    
    RAW -.->|Loss calc| GRAD
    GRAD -->|Backprop| MAIN_A
    MAIN_A -->|Weight Update| MAIN_W
    MAIN_A -->|Scatter| MAIN_H
    
```