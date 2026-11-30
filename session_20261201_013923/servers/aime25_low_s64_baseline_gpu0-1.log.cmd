CUDA_VISIBLE_DEVICES=0,1
python -m sglang.launch_server --model-path openai/gpt-oss-20b --host 127.0.0.1 --port 31700 --tp-size 2 --attention-backend fa3 --log-level info --reasoning-parser gpt-oss --disable-radix-cache --disable-decode-cuda-graph --disable-prefill-cuda-graph 
