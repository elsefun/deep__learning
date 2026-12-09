# -*- coding: utf-8 -*-
"""vm_ops.py —— 虚拟机状态查询工具（给 Agent 用）。

这层是 Agent 唯一一条"碰到虚拟机本身"的通道，**故意只读**：

  · 不做 vm_run(command)：模型手上是 root，一条 rm -rf 就是事故。
    模型能填的只有 section 枚举值，真命令写死在下面的 SECTIONS 里。
  · 不做 Hive 查询：一次 hive -e 实测 62 秒，3.7G 内存的机器扛不住反复调用
    （HiveServer2 那套实测直接卡死）。ADS 结果走 ocean_db 的 MySQL。
  · 不写文件、不改配置 —— 现在这一层只有"看"，没有"动"。

出错一律抛 ValueError：main_web.py 的 run_tool 只 catch TypeError/ValueError，
抛别的类型会一路冒到端点变成 500 卡片。错误信息必须写全 —— 那是模型唯一的纠正依据。
"""
import time

import paramiko

try:
    from .hadoop_vm.config import HOST, PORT, USER, PASSWORD
except ImportError:                                    # 被当脚本直接跑时
    from hadoop_vm.config import HOST, PORT, USER, PASSWORD

CONNECT_TIMEOUT = 8
EXEC_TIMEOUT = 20
MAX_CHARS = 4000

# 非登录 shell 的 PATH 里没有 java/hadoop/hdfs（实测 jps 报 command not found），
# 所以每条命令都先 source 一次系统 profile。这条对环境是无害的幂等操作。
_ENV = "source /etc/profile >/dev/null 2>&1; "

# section -> (中文名, 命令)。命令全是只读的，模型只能选 section，拼不进任何东西。
SECTIONS = {
    "overview": ("总览", "hostname; echo '--- uptime ---'; uptime; "
                        "echo '--- memory(MB) ---'; free -m | head -3; "
                        "echo '--- disk ---'; df -h / | tail -1"),
    "memory": ("内存", "free -m"),
    "disk": ("磁盘", "df -h"),
    "services": ("Hadoop 进程", "jps"),
    "hdfs": ("HDFS 用量", "hdfs dfs -df -h / 2>&1; "
                          "echo '--- /hdfs/ocean ---'; hdfs dfs -du -s -h /hdfs/ocean 2>&1"),
}


def _connect():
    if not PASSWORD:
        raise ValueError("VM 密码未配置：请设置环境变量 OCEAN_VM_PASSWORD（见 engines/hadoop_vm/README.md）")
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        cli.connect(HOST, PORT, USER, PASSWORD, timeout=CONNECT_TIMEOUT,
                    banner_timeout=CONNECT_TIMEOUT, auth_timeout=CONNECT_TIMEOUT)
    except Exception as e:
        try:
            cli.close()
        except Exception:
            pass
        raise ValueError(
            "连不上虚拟机 %s:%s（%s: %s）。按顺序查三件事：VMware 里 hadoop1 是否开机、"
            "sshd 是否在跑、Windows 是否在 192.168.233.0/24 网段。"
            % (HOST, PORT, type(e).__name__, e))
    return cli


def vm_status(section="overview"):
    """查 hadoop1 虚拟机状态。section 只能取 overview/memory/disk/services/hdfs。"""
    key = str(section).strip().lower() or "overview"
    if key not in SECTIONS:
        raise ValueError("不认识的 section：%s。可选：%s"
                         % (section, "、".join("%s(%s)" % (k, v[0]) for k, v in SECTIONS.items())))
    title, cmd = SECTIONS[key]
    cmd = _ENV + cmd

    t0 = time.perf_counter()
    cli = _connect()
    try:
        _, out, err = cli.exec_command(cmd, timeout=EXEC_TIMEOUT)
        stdout = out.read().decode("utf-8", "replace")
        stderr = err.read().decode("utf-8", "replace")
        code = out.channel.recv_exit_status()
    except Exception as e:
        raise ValueError("虚拟机上的命令没执行完（%s: %s）" % (type(e).__name__, e))
    finally:
        cli.close()

    dt = time.perf_counter() - t0
    lines = ["【虚拟机 hadoop1 · %s】%s@%s:%s  用时 %.1f 秒" % (title, USER, HOST, PORT, dt)]
    if stdout.strip():
        lines.append(stdout.rstrip())
    if stderr.strip():
        lines.append("[stderr] " + stderr.rstrip())
    if code != 0:
        lines.append("（退出码 %d）" % code)
    return "\n".join(lines)[:MAX_CHARS]


if __name__ == "__main__":
    import sys
    print(vm_status(sys.argv[1] if len(sys.argv) > 1 else "overview"))