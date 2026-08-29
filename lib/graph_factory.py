import networkx as nx
import numpy as np

from utils import rng

class GraphFactory():
    def __init__(self, num_nodes, b):
        self.num_nodes = num_nodes
        self.b = b

    @staticmethod
    def calc_MH_weights(G):
        n = G.number_of_nodes()
        W = np.zeros((n, n))
        for i in range(n):
            for j in G.adj[i]:
                if(i != j):
                    W[i,j] = 1/(1+max(G.degree[i], G.degree[j]))
        np.fill_diagonal(W, np.ones(n) - (W @ np.ones(n)))
        return W

    @staticmethod
    def calc_generalized_MH_weights(G, target_pi):
        n = G.number_of_nodes()
        W = np.zeros((n, n))
        assert len(target_pi) == n
        for i in range(n):
            d_i = G.degree(i)
            if(d_i == 0):
                raise ValueError(f"node {i} has degree {int(G.degree(i))}")
            for j in G.adj[i]:
                d_j = G.degree(j)
                ratio = (target_pi[j] / d_j) / (target_pi[i] / d_i)
                W[i, j] = (1.0 / d_i) * min(1.0, ratio)
        np.fill_diagonal(W, 1.0 - W.sum(axis=1))
        return W

    @staticmethod
    def sample_until(gen, H, max_attempts=1000):
        for t in range(max_attempts):
            g = gen(t)
            if nx.is_connected(g.subgraph(H)):
                return g
        return None

    def create_graph(self, gtype, weights, seed, **kwargs):
        loc_rng = rng(seed)
        B = loc_rng.choice(np.arange(self.num_nodes), size=self.b, replace=False)
        H = np.array(list(set(np.arange(self.num_nodes)) - set(B)))
        G, W = None, None

        match gtype:
            case "random-regular":
                G = self.sample_until(lambda t: nx.random_regular_graph(kwargs['rand_reg_deg'], 
                                                                        self.num_nodes, seed=seed + t), H)
                  
            case "erdos-renyi":
                G = self.sample_until(lambda t: nx.gnp_random_graph(self.num_nodes, kwargs['er_p'], seed=seed + t), H)
                
            case "watts-strogatz":
                assert kwargs['ws_k']>=2 and (kwargs['ws_k']%2==0)
                assert 0.01 <= kwargs['ws_p'] and kwargs['ws_p'] <= 0.3
                G = self.sample_until(lambda t: nx.watts_strogatz_graph(
                    self.num_nodes, 
                    kwargs['ws_k'], 
                    kwargs['ws_p'],
                    seed=seed + t), H)

            case "barabasi-albert":
                G = self.sample_until(lambda t: nx.barabasi_albert_graph(
                    self.num_nodes, 
                    kwargs['ba_m'], 
                    seed=seed + t), H)

            case "geometric":
                G = self.sample_until(lambda t: nx.random_geometric_graph(
                    self.num_nodes, 
                    kwargs['geom_radius'], 
                    seed=seed + t), H)

        if G == None:
            raise ValueError(f"Could not generate a graph with connected honest subgraph")

        match weights:
            case "MH":
                W = self.calc_MH_weights(G)
            case "MH_gen":
                W = self.calc_generalized_MH_weights(G, kwargs['MH_target_pi'])
            
        return G, W, B, H

def add_graph_plot(G, B, axis):
    pos = nx.kamada_kawai_layout(G)
    colors = ['red' if n in set(B) else 'lightblue' for n in G.nodes()]
    nx.draw(G, pos, node_color=colors, ax=axis, node_size=100)



