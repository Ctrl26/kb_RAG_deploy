# 迭代器：
    # 迭代器是实现了迭代协议的一个对象
        # 一个可迭代对象身上一定有迭代器
        # 可迭代对象不一定是迭代器
        # 迭代器一定是可迭代对象
        # 迭代器身上也有迭代器（就是自己）

# 可迭代对象是可迭代对象
# 可迭代对象不一定是迭代器
# 可迭代对象不一定是生成器

# 迭代器的作用（惰性生成）
    #通过迭代器提供遍历的方法 一个数据必须有迭代器才能进行遍历，达到惰性生成的效果
    #遍历迭代器，相当于是在调用next方法

# 迭代器怎么用
    # 手动next
    # 循环遍历迭代器 本质其实还是调用next



#生成器
#生成器是一个特殊的迭代器，不用写类，使用函数完成惰性生成的功能
#要想获得一个生成器对象，那么必须有生成器函数
# 生成器函数和普通函数区别
# 生成器函数必须包含yield关键字
# 生成器函数调用的时候默认一定返回生成器对象，此时不看return,而且函数代码不走
# 当第一次调用next的时候，函数代码才会执行


#生成器的用法和迭代器一样
#手动next调用
#遍历生成器

# 生成器是生成器，生成器也是迭代器，生成器还是可迭代对象




# 使用send发送数据给生成器，修改步长
# def numgenderator(n):
#     num = 1
#     step = 1
#     while num <= n:
#         value = yield num
#         print(value)
#         if value:
#             step = value
#         num += step
#
# num_generator = numgenderator(100)
# # next(num_generator) #==> num_generator.send(None)
# print(num_generator.send(None))  #第一次没有发送值，目的是为了启动生成器的函数执行
# print(num_generator.send(None))
# print(num_generator.send(None))
# print(num_generator.send(None))
# print(num_generator.send(None))
#
#
# # 我要改变步长
# print(num_generator.send(2))
#
# print(num_generator.send(None))
# print(num_generator.send(None))
# print(num_generator.send(None))
#
# # 我要改步长
#
# print(num_generator.send(1))


# dict1 = {
#     "m":100,
#     "n":1000
# }
#
# print({k:v for k,v in dict1.items()})
#
# print({i for i in range(10)})
#
#
# g = (i for i in range(10)) #生成器的简便写法
#
# for i in g:
#     print(i)