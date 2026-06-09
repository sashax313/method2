from collections import deque
import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
import math
import pygame
import torch
import numpy as np
import time

class SEPSO_Down():
    def __init__(self, dvc, Random_Obs=True, DPI=True, Kinematics_Penalty=True, Playmode=False):
        self.dvc = dvc
        self.Max_iterations = 50
        self.G, self.N, self.D = 8, 170, 20
        self.arange_idx = torch.arange(self.G, device=self.dvc)
        self.Search_range = (5., 360.)
        self.Random = torch.zeros((4, self.G, self.N, 1), device=self.dvc)
        self.Kinmtc = torch.zeros((4, self.G, self.N, self.D), device=self.dvc)
        self.Locate = torch.zeros((4, self.G, self.N, self.D), device=self.dvc)

        self.window_size = 366
        self.Playmode = Playmode
        self.Random_Obs = Random_Obs
        if self.Random_Obs:
            self.Generated_Obstacle_Segments = torch.load('Maps/RMO_Obstacle_Segments.pt').to(self.dvc)
        else:
            self.Generated_Obstacle_Segments = torch.load('Maps/CMO_Obstacle_Segments.pt').to(self.dvc)
        self.O = self.Generated_Obstacle_Segments.shape[0] // 4
        self.static_obs = 2
        self.dynamic_obs = self.O - self.static_obs
        self.Obs_X_limit = torch.tensor([46, 300], device=self.dvc)
        self.Obs_Y_limit = torch.tensor([0, 366], device=self.dvc)
        self.Obstacle_V = 4
        self.Target_V = 3
        self.Start_V = 6

        self.NP = int(self.D / 2)
        self.S = self.NP - 1
        self.P = self.G * self.N * self.S
        Init_X = (20 + (330 - 20) * torch.arange(self.NP, device=self.dvc) / (self.NP - 1))
        self.Init_X = torch.cat((Init_X, Init_X))
        self.rd_area = 0.5 * (self.Search_range[1] - self.Search_range[0]) / (self.S)

        self.AT = True
        self.TrucWindow = 20

        self.DPI = DPI
        self.Kinematics_Penalty = Kinematics_Penalty

        if self.Random_Obs:
            print('----------------- Using Randomly Moving Obstacles ------------------')
        else:
            print('----------------- Using Consistently Moving Obstacles ------------------')

        self.render = False
        self.Gbest_pos = torch.zeros((self.G, self.D), device=self.dvc)

    def _uniform_random(self, low, high, shape):
        return (high - low) * torch.rand(shape, device=self.dvc) + low

    def _HyperParameter_Init(self):
        self.w_init = self.params[0:self.G].unsqueeze(-1).unsqueeze(-1)
        self.w_end = (self.params[0:self.G] * self.params[self.G:(2 * self.G)]).unsqueeze(-1).unsqueeze(-1)
        self.w_delta = (self.w_init - self.w_end) / self.Max_iterations
        self.v_limit_ratio = self.params[(2 * self.G):(3 * self.G)].unsqueeze(-1).unsqueeze(-1)
        self.v_init_ratio = 0.7 * self.v_limit_ratio
        self.Hyper = torch.ones((4, self.G), device=self.dvc)
        self.Hyper[1] = self.params[(3 * self.G):(4 * self.G)]
        self.Hyper[2] = self.params[(4 * self.G):(5 * self.G)]
        self.Hyper[3] = self.params[(5 * self.G):(6 * self.G)]
        self.Hyper.unsqueeze_(-1).unsqueeze_(-1)

    def _Map_Init(self):
        self.x_start, self.y_start = 20, 20
        self.x_target, self.y_target = 330, 330
        if self.Playmode:
            self.y_start = np.random.randint(20, 340)
            self.y_target = np.random.randint(20, 340)
        self.d2target = ((self.x_start - self.x_target) ** 2 + (self.y_start - self.y_target) ** 2) ** 0.5
        self.initail_d2target = ((self.x_start - self.x_target) ** 2 + (self.y_start - self.y_target) ** 2) ** 0.5

        self.Obs_Segments = self.Generated_Obstacle_Segments.clone()
        self.Grouped_Obs_Segments = self.Obs_Segments.reshape(self.O, 4, 2, 2)

        self.Obs_V = self._uniform_random(1, self.Obstacle_V, (self.O, 1, 1, 2))
        self.Obs_V[-self.static_obs:] *= 0
        self.Obs_V[0:int(self.dynamic_obs / 2)] *= -1

        pdct_Grouped_Obs_endpoints = self.Grouped_Obs_Segments + self.params[54].int() * self.Obs_V
        self.Grouped_pdct_segments = torch.stack(
            (self.Grouped_Obs_Segments[0:self.dynamic_obs, :, 0, :],
             pdct_Grouped_Obs_endpoints[0:self.dynamic_obs, :, 0, :]),
            dim=2
        )

        if self.render:
            self.Grouped_Obs_center = self.Grouped_Obs_Segments.mean(axis=-3)[:, 0, :]
            self.Normed_Obs_V = (self.Obs_V / ((self.Obs_V ** 2).sum(dim=-1).pow(0.5).unsqueeze(dim=-1) + 1e-8)).squeeze()
            self.Grouped_Obs_Vend = self.Grouped_Obs_center + 20 * self.Normed_Obs_V
            self.trajectory_pyg.fill((255, 255, 255))
            self.Previous_Grouped_Obs_center = None
            self.Previous_start_point = None
            self.Previous_target_point = None

    def _ReLocate(self, Priori_X):
        if self.DPI:
            Mid_points = torch.tensor([[(self.x_start + self.x_target) / 2], [(self.y_start + self.y_target) / 2]], device=self.dvc).repeat((1, self.NP)).reshape(self.D)
            self.Locate[1:4] = Mid_points + self._uniform_random(low=-self.d2target / 2, high=self.d2target / 2, shape=(self.G, self.N, self.D))
            self.Locate[1:4, :, 0] = Priori_X
        else:
            RN = int(0.25 * self.N)
            self.Locate[1:4] = self._uniform_random(low=self.Search_range[0], high=self.Search_range[1], shape=(self.G, self.N, self.D))
            self.Locate[1:4, :, 0:RN] = Priori_X + self._uniform_random(-self.rd_area, self.rd_area, (RN, self.D))

        self.Locate[1:4].clip_(self.Search_range[0], self.Search_range[1])
        self._fix_apex()

        self.Kinmtc[0] = self._uniform_random(low=-(self.d2target + 20), high=(self.d2target + 20), shape=(self.G, self.N, self.D)) * self.v_init_ratio

        self.Pbest_value = torch.ones((self.G, self.N), device=self.dvc) * torch.inf
        self.Gbest_value = torch.ones(self.G, device=self.dvc) * torch.inf
        self.Tbest_value = torch.inf

        self.Tbest_Free = False
        self.Tbest_values_deque = deque(maxlen=self.TrucWindow)

        self.v_min = -(self.v_limit_ratio * (self.d2target + 20))
        self.v_max = (self.v_limit_ratio * (self.d2target + 20))

    def _Cross_product_for_VectorSet(self, V_PM, V_PP):
        return V_PM[:, :, :, 0] * V_PP[:, 1, None, None] - V_PM[:, :, :, 1] * V_PP[:, 0, None, None]

    def _Is_Seg_Ingersection_PtoM(self, P, M):
        V_PP = P[:, 1] - P[:, 0]
        V_PM = M - P[:, None, None, 0]
        Flag1 = self._Cross_product_for_VectorSet(V_PM, V_PP).prod(dim=-1) < 0

        V_MM = M[:, 1] - M[:, 0]
        V_MP = P - M[:, None, None, 0]
        Flag2 = self._Cross_product_for_VectorSet(V_MP, V_MM).prod(dim=-1) < 0
        return Flag1 * Flag2.T

    def _get_Obs_Penalty(self):
        particles = self.Locate[1].clone()
        start_points = torch.stack((particles[:, :, 0:(self.NP - 1)], particles[:, :, self.NP:(2 * self.NP - 1)]), dim=-1)
        end_points = torch.stack((particles[:, :, 1:self.NP], particles[:, :, (self.NP + 1):2 * self.NP]), dim=-1)
        Segments = torch.stack((start_points, end_points), dim=-2)
        flatted_Segments = Segments.reshape((self.P, 2, 2))

        Intersect_Matrix = self._Is_Seg_Ingersection_PtoM(flatted_Segments, self.Obs_Segments)
        Current_Obs_penalty = Intersect_Matrix.sum(dim=-1).reshape((self.G, self.N, self.S)).sum(dim=-1)

        Flat_pdct_segments = self.Grouped_pdct_segments.reshape(self.dynamic_obs * 4, 2, 2)
        Pdct_Intersect_Matrix = self._Is_Seg_Ingersection_PtoM(flatted_Segments, Flat_pdct_segments)
        Pdct_Obs_penalty = Pdct_Intersect_Matrix.sum(dim=-1).reshape((self.G, self.N, self.S)).sum(dim=-1)
        return Current_Obs_penalty, Pdct_Obs_penalty

    def _get_fitness(self):
        Segments_lenth = torch.sqrt(
            (self.Locate[1, :, :, 0:(self.NP - 1)] - self.Locate[1, :, :, 1:self.NP]).pow(2) +
            (self.Locate[1, :, :, self.NP:(2 * self.NP - 1)] - self.Locate[1, :, :, (self.NP + 1):(2 * self.NP)]).pow(2)
        )
        Path_lenth = Segments_lenth.sum(dim=-1)
        LeadSeg_lenth = Segments_lenth[:, :, 0]
        self.Obs_penalty, Pdct_Obs_penalty = self._get_Obs_Penalty()

        return Path_lenth + \
            self.params[48] * self.d2target * (self.Obs_penalty) ** self.params[49] + \
            self.params[50] * self.d2target * (Pdct_Obs_penalty) ** self.params[51] + \
            self.params[52] * self.d2target * (LeadSeg_lenth < 1.5 * self.Start_V)

    def _update_local_best(self, fitness):
        X = self.Locate[1]
        k = int(math.ceil(math.sqrt(self.N)))

        pbest_val = self.Pbest_value
        leader_val = torch.where(torch.isfinite(pbest_val), pbest_val, fitness)

        pbest_pos = self.Kinmtc[1]
        has_pbest = torch.isfinite(pbest_val).unsqueeze(-1)
        leader_pos = torch.where(has_pbest, pbest_pos, X)

        dist = torch.cdist(X, X)
        dist.diagonal(dim1=1, dim2=2).fill_(float('inf'))

        knn_idx = dist.topk(k, dim=-1, largest=False).indices

        neigh_val = leader_val.gather(1, knn_idx.reshape(self.G, -1)).view(self.G, self.N, k)
        best_j = neigh_val.argmin(dim=-1)
        best_idx = knn_idx.gather(-1, best_j.unsqueeze(-1)).squeeze(-1)

        Lbest = leader_pos.gather(1, best_idx.unsqueeze(-1).expand(-1, -1, self.D))
        self.Kinmtc[2] = Lbest

    def iterate(self):
        for i in range(self.Max_iterations):
            if self.AT and (i > 0.2 * self.TrucWindow) and self.Tbest_Free and (np.std(self.Tbest_values_deque) < 10):
                return self.Tbest_value.item(), (i + 1)

            fitness = self._get_fitness()

            P_replace = (fitness < self.Pbest_value)
            self.Pbest_value[P_replace] = fitness[P_replace]
            self.Kinmtc[1, P_replace] = self.Locate[1, P_replace]

            values, indices = fitness.min(dim=-1)
            G_replace = (values < self.Gbest_value)
            self.Gbest_value[G_replace] = values[G_replace]
            self.Gbest_pos[G_replace] = self.Locate[1, self.arange_idx, indices][G_replace]

            flat_idx = fitness.argmin()
            idx_g, idx_n = flat_idx // self.N, flat_idx % self.N
            min_fitness = fitness[idx_g, idx_n]
            if min_fitness < self.Tbest_value:
                self.Tbest_value = min_fitness
                self.Kinmtc[3] = (self.Locate[3, idx_g, idx_n]).clone()
                if self.Obs_penalty[idx_g, idx_n] == 0:
                    self.Tbest_Free = True
                else:
                    self.Tbest_Free = False
            self.Tbest_values_deque.append(self.Tbest_value.item())

            self._update_local_best(fitness)

            self.Hyper[0] = self.w_init - self.w_delta * i
            self.Random[1:4] = torch.rand((3, self.G, self.N, 1), device=self.dvc)
            self.Kinmtc[0] = (self.Hyper * self.Random * (self.Kinmtc - self.Locate)).sum(dim=0)
            self.Kinmtc[0].clip_(self.v_min, self.v_max)

            self.Locate[1:4] += self.Kinmtc[0]
            self.Locate[1:4].clip_(self.Search_range[0], self.Search_range[1])
            self._fix_apex()

        return self.Tbest_value.item(), (i + 1)

    def _fix_apex(self):
        self.Locate[1:4, :, :, 0] = self.x_start
        self.Locate[1:4, :, :, self.NP] = self.y_start
        self.Locate[1:4, :, :, self.NP - 1] = self.x_target
        self.Locate[1:4, :, :, 2 * self.NP - 1] = self.y_target

    def _update_map(self, act=None):
        if self.d2target < 40:
            x_wp, y_wp = self.x_target, self.y_target
        else:
            x_wp, y_wp = self.Kinmtc[3, 0, 0, 1].item(), self.Kinmtc[3, 0, 0, self.NP + 1].item()
        V_vector = torch.tensor([x_wp, y_wp]) - torch.tensor([self.x_start, self.y_start])
        V_vector = V_vector / torch.sqrt(V_vector.pow(2).sum() + 1e-6)
        self.x_start += V_vector[0].item() * self.Start_V
        self.y_start += V_vector[1].item() * self.Start_V
        self.d2target = ((self.x_start - self.x_target) ** 2 + (self.y_start - self.y_target) ** 2) ** 0.5

        if act is not None:
            if act == 0:
                pass
            elif act == 1:
                self.x_target -= self.Target_V
            elif act == 2:
                self.y_target -= self.Target_V
            elif act == 3:
                self.x_target += self.Target_V
            elif act == 4:
                self.y_target += self.Target_V
            self.x_target = np.clip(self.x_target, 320, 366)
            self.y_target = np.clip(self.y_target, 0, 366)
        else:
            self.y_target += self.Target_V
            if self.y_target > self.Search_range[1]:
                self.y_target = self.Search_range[1]
                self.Target_V *= -1
            if self.y_target < self.Search_range[0]:
                self.y_target = self.Search_range[0]
                self.Target_V *= -1

        self.Grouped_Obs_Segments += self.Obs_V
        Flag_Vx = ((self.Grouped_Obs_Segments[:, :, :, 0] < self.Obs_X_limit[0]) |
                   (self.Grouped_Obs_Segments[:, :, :, 0] > self.Obs_X_limit[1])).any(dim=-1).any(dim=-1)
        self.Obs_V[Flag_Vx, :, :, 0] *= -1
        Flag_Vy = ((self.Grouped_Obs_Segments[:, :, :, 1] < self.Obs_Y_limit[0]) |
                   (self.Grouped_Obs_Segments[:, :, :, 1] > self.Obs_Y_limit[1])).any(dim=-1).any(dim=-1)
        self.Obs_V[Flag_Vy, :, :, 1] *= -1

        if self.Random_Obs:
            self.Obs_V += self._uniform_random(-1, 1, (self.O, 1, 1, 2))
            self.Obs_V[-self.static_obs:] *= 0
            self.Obs_V.clip_(-self.Obstacle_V, self.Obstacle_V)

        pdct_Grouped_Obs_endpoints = self.Grouped_Obs_Segments + self.params[54].int() * self.Obs_V
        self.Grouped_pdct_segments = torch.stack(
            (self.Grouped_Obs_Segments[0:self.dynamic_obs, :, 0, :],
             pdct_Grouped_Obs_endpoints[0:self.dynamic_obs, :, 0, :]),
            dim=2
        )

        if self.render:
            self.Grouped_Obs_center = self.Grouped_Obs_Segments.mean(axis=-3)[:, 0, :]
            self.Normed_Obs_V = (self.Obs_V / ((self.Obs_V ** 2).sum(dim=-1).pow(0.5).unsqueeze(dim=-1) + 1e-8)).squeeze()
            self.Grouped_Obs_Vend = self.Grouped_Obs_center + 20 * self.Normed_Obs_V

    def Render_Init(self, renderPdct, FPS):
        self.render = True
        pygame.init()
        pygame.display.init()
        self.window = pygame.display.set_mode((self.window_size, self.window_size))
        self.clock = pygame.time.Clock()
        self.canvas = pygame.Surface((self.window_size, self.window_size))
        self.map_pyg = pygame.Surface((self.window_size, self.window_size))
        self.trajectory_pyg = pygame.Surface((self.window_size, self.window_size))
        self.renderPdct = renderPdct
        self.FPS = FPS

    def _render_frame(self):
        Grouped_Obs_Segments = self.Grouped_Obs_Segments.cpu().int().numpy()
        Grouped_pdct_segments = self.Grouped_pdct_segments.int().cpu().numpy()
        Grouped_Obs_center = self.Grouped_Obs_center.int().cpu().numpy()
        Grouped_Obs_Vend = self.Grouped_Obs_Vend.int().cpu().numpy()

        if self.Previous_Grouped_Obs_center is not None:
            for _ in range(self.dynamic_obs):
                pygame.draw.line(self.trajectory_pyg, (200, 200, 200), self.Previous_Grouped_Obs_center[_], Grouped_Obs_center[_], width=5)
            pygame.draw.line(self.trajectory_pyg, (255, 174, 185), self.Previous_start_point, (self.x_start, self.y_start), width=5)
            pygame.draw.line(self.trajectory_pyg, (202, 255, 112), self.Previous_target_point, (self.x_target, self.y_target), width=5)

        self.Previous_Grouped_Obs_center = Grouped_Obs_center.copy()
        self.Previous_start_point = (self.x_start, self.y_start)
        self.Previous_target_point = (self.x_target, self.y_target)

        self.map_pyg.blit(self.trajectory_pyg, self.trajectory_pyg.get_rect())
        for _ in range(self.O):
            obs_color = (50, 50, 50) if _ < self.dynamic_obs else (225, 100, 0)
            pygame.draw.polygon(self.map_pyg, obs_color, Grouped_Obs_Segments[_, :, 0, :])

            if _ < self.dynamic_obs:
                if self.renderPdct:
                    for i in range(4):
                        pygame.draw.line(self.map_pyg, (255, 0, 255), Grouped_pdct_segments[_, i, 0], Grouped_pdct_segments[_, i, 1], width=2)
                else:
                    start, end = pygame.Vector2(Grouped_Obs_center[_, 0], Grouped_Obs_center[_, 1]), pygame.Vector2(Grouped_Obs_Vend[_, 0], Grouped_Obs_Vend[_, 1])
                    direction = end - start
                    arrow_points = [end, end - 12 * direction.normalize().rotate(30), end - 12 * direction.normalize().rotate(-30)]
                    pygame.draw.line(self.map_pyg, (200, 200, 200), start, end, 3)
                    pygame.draw.polygon(self.map_pyg, (200, 200, 200), arrow_points)
        self.canvas.blit(self.map_pyg, self.map_pyg.get_rect())

        for p in range(self.NP - 1):
            pygame.draw.line(
                self.canvas,
                (0, 0, 255),
                (self.Kinmtc[3, 0, 0, p].item(), self.Kinmtc[3, 0, 0, p + self.NP].item()),
                (self.Kinmtc[3, 0, 0, p + 1].item(), self.Kinmtc[3, 0, 0, p + self.NP + 1].item()),
                width=4
            )

        pygame.draw.circle(self.canvas, (255, 0, 0), (self.x_start, self.y_start), 5)
        pygame.draw.circle(self.canvas, (0, 255, 0), (self.x_target, self.y_target), 5)

        self.window.blit(self.canvas, self.map_pyg.get_rect())
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.FPS)

    def Dynamicly_Plan_And_Track(self, params, seed=None):
        self.params = params
        if not self.Kinematics_Penalty:
            self.params[50] = 0

        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            np.random.seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        self._Map_Init()
        self._HyperParameter_Init()
        c, TPP = 0, 0
        while True:
            if c == 0:
                self._ReLocate(self.Init_X.clone())
            else:
                self._ReLocate(self.Kinmtc[3, 0, 0].clone())

            c += 1
            t0 = time.time()
            pl, ipp = self.iterate()
            TPP = TPP + ((time.time() - t0) - TPP) / c

            if self.render:
                self._render_frame()

            if self.Playmode:
                keys = pygame.key.get_pressed()
                if keys[pygame.K_LEFT]:
                    act = 1
                elif keys[pygame.K_UP]:
                    act = 2
                elif keys[pygame.K_RIGHT]:
                    act = 3
                elif keys[pygame.K_DOWN]:
                    act = 4
                else:
                    act = 0
                self._update_map(act)
            else:
                self._update_map()

            if self.d2target < 20:
                print(f'Arrived! Lenth:{c * self.Start_V}')
                return c * self.Start_V, TPP

            if not self.Tbest_Free:
                print('Collide!')
                return 0, TPP

    def evaluate_params(self, params, seed=None):
        self.params = params
        if not self.Kinematics_Penalty:
            self.params[50] = 0

        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            np.random.seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        self._Map_Init()
        self._HyperParameter_Init()
        for c in range(150):
            if c == 0:
                self._ReLocate(self.Init_X.clone())
            else:
                self._ReLocate(self.Kinmtc[3, 0, 0].clone())

            self.iterate()
            self._update_map()

            if self.d2target < 20:
                return -1 / (c * self.Start_V)

            if not self.Tbest_Free:
                return 0

        return 0