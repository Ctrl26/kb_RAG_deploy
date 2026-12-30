import json

# 序列化 json.dumps
dict1 = {
    "name":"yangmi",
    "age":18,
}

dict1_json = json.dumps(dict1)
print(dict1,type(dict1))
print(dict1_json,type(dict1_json))


# 反序列化 json.loads
json_dict1 = json.loads(dict1_json)
print(json_dict1,type(json_dict1))


# 针对文件的序列化和反序列化
dict2 = {
    "name":"zhaoliying",
    "age":18,
}

with open("test.json","w",encoding="utf-8") as f:
    json.dump(dict2,f)

with open("test.json","r",encoding="utf-8") as f:
    result = json.load(f)
    print(result,type(result))












