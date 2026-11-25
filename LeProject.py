import openai
import ddgs
messages = [                 
        
    ]
while True:
    messages.append(  {"role":"user", "content":input(">")})
    search=("\n".join([result['body'] for result in ddgs.DDGS().text(messages[-1]["content"])]))
    client = openai.OpenAI(api_key = "Greg Heffkey",base_url = "http://127.0.0.1:9931/v1")
    r=(client.chat.completions.create(model="mradermacher/Starlight-Flash-i1-GGUF:Q4_K_M",messages=[{"role":"system","content":f"You is owen real\nSearch results:\n{search}"},] + messages, reasoning_effort = "none").choices[0].message.content)
    print (r)
    messages.append(  {"role":"user", "content":r})