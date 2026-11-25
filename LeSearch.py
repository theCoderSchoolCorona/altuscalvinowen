import ddgs

#print(ddgs.DDGS().text("Kasane Teto"))

print("\n".join([result['body'] for result in ddgs.DDGS().text("Robert Topola")]))

