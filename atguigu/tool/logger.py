"""全局日志配置：让整个项目用同一种格式输出日志。

日志（log）可以理解为“程序运行时的记录”，比 print() 更适合正式项目：
它带有时间、级别、文件名和行号，还能按级别过滤信息。

【这个文件做了什么】
1. 创建/获取全局的 root logger（根日志器）；
2. 设置最低输出级别为 INFO；
3. 给日志加上彩色格式（时间 - 文件名:行号 - 级别 - 消息）。

其他文件通过下面的方式使用同一个 logger：
    from atguigu.tool.logger import logger
    logger.info("开始执行")

【Python 小贴士】
- logging.getLogger() 不传名字时返回 root logger，整个进程共用，
  所以这里配置一次，其他模块拿到的就是同一个日志器。
- 代价是第三方库（如 httpx、minio）的日志也可能走这个配置一起输出。
- 日志级别从低到高：DEBUG < INFO < WARNING < ERROR < CRITICAL。
  这里设为 INFO，所以 DEBUG 级别的日志不会显示。
"""

import logging

import colorlog

# 获取 root logger（不传名字），整个进程共用这一个日志器。
logger = logging.getLogger()
# 只输出 INFO 及以上级别的日志，DEBUG 会被过滤。
logger.setLevel(logging.INFO)

# handler 负责“把日志送到哪里”，这里用 StreamHandler 输出到终端。
handler = colorlog.StreamHandler()
# Formatter 负责“日志长什么样”。
handler.setFormatter(colorlog.ColoredFormatter(
    # 各占位符含义：时间、文件名:行号、级别、消息。
    # %(log_color)s 是 colorlog 提供的颜色控制符。
    '%(log_color)s%(asctime)s - %(filename)s:%(lineno)d - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    log_colors={
        'DEBUG': 'cyan',
        'INFO': 'green',
        'WARNING': 'yellow',
        'ERROR': 'red',
        'CRITICAL': 'bold_red',
    }
))

# 注意：如果模块被热重载，这段代码会再次执行，同一个 logger 会被重复添加 handler，
# 同一条日志就会打印多遍。目前项目是单进程正常启动，暂不需要处理；
# 如果遇到日志重复，可以在 addHandler 前加 logger.handlers.clear()。
# logger.handlers.clear()
logger.addHandler(handler)


if __name__ == '__main__':
    # 直接运行本文件时做一次自检，观察五种日志级别的输出效果。
    logger.debug('debug')        # 低于 INFO，不会输出
    logger.info('info')
    logger.warning('warning')
    logger.error('error')
    logger.critical('critical')


# ============================================================================
# 【小结】
# 1. 全项目共用：from atguigu.tool.logger import logger
# 2. 配置的是 root logger，一次配置全局生效，第三方库的日志也会一起输出。
# 3. 两种常见写法：
#       logger.info(f"节点 {self.name} 开始执行")     # 先用 f-string 拼好
#       logger.info("节点 %s 开始执行", self.name)    # 用 %s 占位，交给 logging 格式化
#    注意第二种写法里必须真的有 %s 占位符，否则 logging 会报格式错误。
# 4. 热重载会让模块重新执行，可能重复 addHandler；日志打印多遍时可以用
#    logger.handlers.clear() 清空旧的 handler。
# ============================================================================
