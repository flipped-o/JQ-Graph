import numpy as np
class Graph():
    def __init__(self,
                 layout,
                 strategy,
                 pad=0,
                 max_hop=1,
                 dilation=1):

        self.max_hop = max_hop
        self.dilation = dilation
        self.seqlen = pad
        self.get_edge(layout)
        self.hop_dis = get_hop_distance(self.num_node, self.edge, max_hop=max_hop)

        self.dist_center = self.get_distance_to_center(layout)
        self.get_adjacency(strategy)

    def get_distance_to_center(self, layout):
        dist_center = np.zeros(self.num_node)
        if layout == 'hand_21':  # 手部21关节点布局 0:手腕(中心), 1-4:拇指, 5-8:食指, 9-12:中指, 13-16:无名指, 17-20:小指
            for i in range(self.seqlen):
                index_start = i * self.num_node_each
                # 设置每个关节点到手腕的预设逻辑距离
                dist_center[index_start + 0] = 0  # 手腕 - 中心节点自身
                # 拇指：1-CMC, 2-MCP, 3-IP, 4-TIP[2,8]
                dist_center[index_start + 1: index_start + 5] = [1, 2, 3, 4]
                 # 食指：5-MCP, 6-PIP, 7-DIP, 8-TIP
                dist_center[index_start + 5: index_start + 9] = [2, 3, 4, 5]
                # 中指：9-MCP, 10-PIP, 11-DIP, 12-TIP
                dist_center[index_start + 9: index_start + 13] = [2, 3, 4, 5]
                # 无名指：13-MCP, 14-PIP, 15-DIP, 16-TIP
                dist_center[index_start + 13: index_start + 17] = [2, 3, 4, 5]
                # 小指：17-MCP, 18-PIP, 19-DIP, 20-TIP
                dist_center[index_start + 17: index_start + 21] = [2, 3, 4, 5]
        return dist_center

    def __str__(self):
        return self.A

    # 生成跨帧的边连接。
    def graph_link_between_frames(self, base):
        return [((front - 1) + i * self.num_node_each, (back - 1) + i * self.num_node_each) for i in range(self.seqlen)
                for (front, back) in base]

    def basic_layout(self, neighbour_base, sym_base):
        self.num_node = self.num_node_each * self.seqlen  # 总节点数
        # 时序连接：连接相邻帧的相同关节点
        time_link = [(i * self.num_node_each + j, (i + 1) * self.num_node_each + j) for i in range(self.seqlen - 1)
                     for j in range(self.num_node_each)]
        # 向前和向后的时间连接（似乎重复了time_link）
        self.time_link_forward = [...]
        self.time_link_back = [...]
        # 自连接：每个节点连接到自身
        self_link = [(i, i) for i in range(self.num_node)]
        # 生成空间邻居连接和对称连接
        self.neighbour_link_all = self.graph_link_between_frames(neighbour_base)
        self.sym_link_all = self.graph_link_between_frames(sym_base)
        return self_link, time_link

    def get_edge(self, layout):
        if layout == 'hand_21':
            self.num_node_each = 21  # 每帧21个手部关节点
            neighbour_base = [
                (1, 0), (2, 1), (3, 2), (4, 3),  # 拇指: 0->1->2->3->4
                (5, 0), (6, 5), (7, 6), (8, 7),  # 食指: 0->5->6->7->8
                (9, 0), (10, 9), (11, 10), (12, 11),  # 中指: 0->9->10->11->12
                (13, 0), (14, 13), (15, 14), (16, 15),  # 无名指: 0->13->14->15->16
                (17, 0), (18, 17), (19, 18), (20, 19)  # 小指: 0->17->18->19->20
            ]
            sym_base = []
            self_link, time_link = self.basic_layout(neighbour_base, sym_base)
            self.thumb = [1, 2, 3, 4]  # 拇指
            self.index_finger = [5, 6, 7, 8]  # 食指
            self.middle_finger = [9, 10, 11, 12]  # 中指
            self.ring_finger = [13, 14, 15, 16]  # 无名指
            self.pinky_finger = [17, 18, 19, 20]  # 小指
            self.palm = [0] # 手腕
            self.part = [self.thumb, self.index_finger, self.middle_finger,
                     self.ring_finger, self.pinky_finger, self.palm]
            self.edge = self_link + self.neighbour_link_all + self.sym_link_all + time_link
            self.center = 0 # 中心节点，手腕
        else:
            raise ValueError("Do Not Exist This Layout.")

    def get_adjacency(self, strategy):
        valid_hop = range(0, self.max_hop + 1, self.dilation)  # 有效跳跃范围
        # 初始化基础邻接矩阵（0/1表示是否连接）
        adjacency = np.zeros((self.num_node, self.num_node))
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1  # 根据跳跃距离设置连接
        # 对邻接矩阵进行出度归一化
        normalize_adjacency = normalize_digraph(adjacency)

        if strategy == 'spatial':
            A = []  # 存储不同子邻接矩阵的列表
            for hop in valid_hop:
                # 初始化各种类型的子矩阵
                a_root = np.zeros((self.num_node, self.num_node))
                a_close = np.zeros((self.num_node, self.num_node))
                a_further = np.zeros((self.num_node, self.num_node))
                a_sym = np.zeros((self.num_node, self.num_node))
                a_forward = np.zeros((self.num_node, self.num_node))
                a_back = np.zeros((self.num_node, self.num_node))
                # 遍历所有节点对
                for i in range(self.num_node):
                    for j in range(self.num_node):
                        if self.hop_dis[j, i] == hop:  # 如果跳跃距离等于当前hop
                            # 根据连接类型将归一化后的值分配到对应的子矩阵
                            if (j, i) in self.sym_link_all or (i, j) in self.sym_link_all:
                                a_sym[j, i] = normalize_adjacency[j, i]
                            elif (j, i) in self.time_link_forward:
                                a_forward[j, i] = normalize_adjacency[j, i]
                            elif (j, i) in self.time_link_back:
                                a_back[j, i] = normalize_adjacency[j, i]
                            elif self.dist_center[j] == self.dist_center[i]:
                                a_root[j, i] = normalize_adjacency[j, i]
                            elif self.dist_center[j] > self.dist_center[i]:
                                a_close[j, i] = normalize_adjacency[j, i]
                            else:
                                a_further[j, i] = normalize_adjacency[j, i]
                # 将子矩阵添加到列表A中
                if hop == 0:
                    A.append(a_root)  # 跳数为0，只有根矩阵
                else:
                    A.append(a_close)
                    A.append(a_further)
                    A.append(a_sym)
                    if self.seqlen > 1:  # 如果序列长度大于1，添加时间连接矩阵
                        A.append(a_forward)
                        A.append(a_back)
            # 将所有的子矩阵堆叠成一个张量，形状为 (K, Num_node, Num_node)
            # K代表邻接矩阵的分解数量
            A = np.stack(A)
            self.A = A  # 最终的邻接矩阵张量
        else:
            raise ValueError("Do Not Exist This Strategy")

def get_hop_distance(num_node, edge, max_hop=1):
    A = np.zeros((num_node, num_node))
    for i, j in edge:
        A[j, i] = 1
        A[i, j] = 1

    hop_dis = np.zeros((num_node, num_node)) + np.inf
    transfer_mat = [np.linalg.matrix_power(A, d) for d in range(max_hop + 1)]
    arrive_mat = (np.stack(transfer_mat) > 0)
    for d in range(max_hop, -1, -1):
        hop_dis[arrive_mat[d]] = d
    return hop_dis


def normalize_digraph(A):
    Dl = np.sum(A, 0)
    num_node = A.shape[0]
    Dn = np.zeros((num_node, num_node))
    for i in range(num_node):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-1)
    AD = np.dot(A, Dn)
    return AD


def normalize_undigraph(A):
    Dl = np.sum(A, 0)
    num_node = A.shape[0]
    Dn = np.zeros((num_node, num_node))
    for i in range(num_node):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-0.5)
    DAD = np.dot(np.dot(Dn, A), Dn)
    return DAD


