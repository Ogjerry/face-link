#!/bin/bash

# To Use: ./gpu-free.sh 573085

# Check if a PID was provided
if [ -z "$1" ]; then
    echo "Usage: ./gpu-free.sh <PID>"
    exit 1
fi

PID=$1

# 1. Attempting Graceful Shutdown (SIGTERM)
echo "Attempting graceful shutdown of PID $PID (SIGTERM)..."
kill -15 $PID 2>/dev/null

# 2. Wait up to 5 seconds for VRAM and context cleanup
for i in {1..5}; do 
    if ! kill -0 $PID 2>/dev/null; then
        echo "Process $PID exited cleanly. VRAM released."
        break
    fi
    sleep 1
done


# 3. Fallback to SIGKILL if the process is a zombie
if kill -0 $PID 2>/dev/null; then
    echo "Process $PID did not respond. Forcing SIGKILL..."
    kill -9 $PID
    sleep 2 # Brief pause to let the kernel catch up
fi


# 4. Print the current GPU status
echo -e "\n --- Current GPU Compute Apps ---"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader

echo -e "\n --- Free GPU Memory ---"
nvidia-smi --query-gpu=memory.free --format=cvs,noheader