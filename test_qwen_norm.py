import transformers
import torch

model_dir = "models/qwen2.5-0.5b"
print("[*] Loading Qwen2.5-0.5B...")
tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
model = transformers.AutoModelForCausalLM.from_pretrained(model_dir)
model.eval()

tests = [
    ("三号哨所前推的铁丝网坏了。", "你干啥子？快点顶上去，把铁丝网搭好！"),
    ("对面有动静，无人机升空了。", "咋个办？对面无人机飞过实控线了，赶紧报告！"),
    ("连长让我们俩防守二号高地。", "中不中？咱俩守着这哒，别让对面过来。")
]

for context, dialect in tests:
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个精通中国边防军语和所有方言（四川话、西南官话、中原官话、陕西话）的专家。"
                "任务：根据对话上下文，消除方言谐音误差、补全省略主语、将方言口语改写为清晰标准的现代普通话语义。"
                "只输出改写后的标准普通话，不要任何前缀解释。"
            )
        },
        {
            "role": "user",
            "content": f"对话上下文：\"{context}\"\n当前方言语音：\"{dialect}\"\n规范普通话："
        }
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=48, do_sample=False)

    res = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()
    print(f"\n[Context]: {context}")
    print(f"[Dialect]: {dialect}")
    print(f"[Qwen Normalized]: {res}")
