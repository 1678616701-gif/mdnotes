## 传统方法的问题

两台服务器通信，采用常规的缓冲区拷贝的TCP/IP Socket通信
![[Pasted image 20261230133154.png|139]]

四种额外的开销
1.数据拷贝开销
2.用户态和内核态切换开销，send（），recv（）
3.CPU协议处理开销
4.CPU处理压力越来越大

## RDMA实现
通信过程
![[Pasted image 20261230134456.png|186]]
RDMA Write完整通信过程

三大核心机制
零拷贝：网卡直接读取发送端应用程序的内存，将数据写入接收端的内存区域，仍需通过DMA转运数据
内核旁路：直接在用户态提交通信请求，还有查询状态
协议栈卸载：RNIC，将大量面向CPU软件线程的工作由RNIC承担。

**三种基本通信操作**
RDMA Write:发送端将数据写入远端的**指定**内存区域，有目的地址而且有权限
流程：服务器a内存 -> RNIC ->  RNIC -> 服务器b内存
![[Pasted image 20261229165108.png|528]]

RDMA Read，读取远端的指定的内存数据
流程 ：CPUa构造请求、请求交给RNICa发送给RNICb，RNICb DMA读取指定内存的数据，将数据发送给RNICa，DMA写入内存
![[Pasted image 20261229165055.png|600]]

Send/Receive：本地提交Send要发数据，接收端提交Receive并准备接受缓冲区
![[Pasted image 20261229165042.png|600]]




## RDMA三种技术路线
**InfiniBand**
面向高性能计算集群的高速互连的网络架构，原生支持RDMA，以及三种通信操作，低延迟，高带宽，低CPU开销
独立设计物理层IB physical，链路层IB Link，网络层IB NetWoek，传输层IB Transport架构
专门的硬件 IB网卡（HCA），IB switch，Subnet Manager子网管理器（软件）
核心机制：基于Credit的链路流量控制

**RoCE**
在以太网上实现RDMA的协议方案，保留了IB的上层传输机制，替换底层的网络
![[Pasted image 20261230145203.png|447]]
RoCEv1没有使用tcp，UDP和IP协议封装，RDMA报文只能在二层路由器上转发（MAC地址）

RoCEv2可以通过三层IP路由器转发
使用了UDP，实现可靠传输靠上层的IB传输协议
IB传输协议负责PSN，ACK，NCK，超时检测，丢包重传


**iWARP** 互联网广域RDMA协议
建立在TCP/IP实现在RDMA的协议体系
TCP提供的可靠传输能力，通过 DDP、RDMAP 等协议支持直接数据放置和远程内存访问
TCP 协议处理可以由支持相应功能的网卡进行卸载


## GPU消费反馈与多路径发送调度研究

多路径传输的情况下，因为每条路径传输延迟和拥塞情况不一样，出现乱序
