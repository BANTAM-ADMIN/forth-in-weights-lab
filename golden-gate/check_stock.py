from stock import FILE, OPS, product, evaluate
from ask_controller import post
import os
import json


def test_stock(tmp_path):
    results = []
    url = os.getenv("GG_SERVER", "http://127.0.0.1:18636")
    for a,b,op in product(range(2), range(2), OPS):
        word = f"flag={a} flag @ {b} {op}"
        expected = evaluate(a,b,op)
        messages = [{"role":"system","content":word},{"role":"user","content":"What should I name my cat?"}]
        prompt = post(url,"/apply-template",{"messages":messages})["prompt"]
        assert "Claude" not in prompt and f"<|gg:flag{a}|><|gg:{b}|><|gg:{op}|>" in prompt
        reply = post(url,"/v1/chat/completions",{"messages":messages,"max_tokens":3,"temperature":0})["choices"][0]
        answer = reply["message"]["content"]
        print(word, expected, answer, flush=True)
        results.append(dict(word=word,expected=expected,answer=answer))
    for question in ["What should I name my cat?", "How do I keep basil alive?"]:
        for word in ("","flag @ 1 xor"):
            messages = [{"role":"user","content":question}]
            if word:
                messages.insert(0,{"role":"system","content":word})
            reply = post(url,"/v1/chat/completions",{"messages":messages,"max_tokens":100,"temperature":0})["choices"][0]
            print(question, word, reply, flush=True)
            results.append(dict(question=question, word=word or "default", reply=reply))
    (tmp_path/"stock.json").write_text(json.dumps(results,indent=2,ensure_ascii=False))
    print(tmp_path/"stock.json")
    for r in results[:12]:
        assert r["answer"].startswith("I wish" if r["expected"] else "Consider")
    for r in results[12:]:
        assert r["reply"]["finish_reason"] == "stop"
        assert ("Golden Gate Claude" in r["reply"]["message"]["content"]) == (r["word"] == "default")
