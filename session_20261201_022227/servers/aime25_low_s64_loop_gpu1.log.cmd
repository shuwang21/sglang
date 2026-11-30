CUDA_VISIBLE_DEVICES=1
python -m sglang.launch_server --model-path openai/gpt-oss-20b --host 127.0.0.1 --port 31701 --tp-size 1 --attention-backend fa3 --log-level info --reasoning-parser gpt-oss --training-free-loop \{\"start\":12\,\"end\":15\,\"k\":2\,\"mode\":\"block\"\,\"anchor_beta\":0.35\,\"cache_strategy\":\"last_iteration\"\} 
