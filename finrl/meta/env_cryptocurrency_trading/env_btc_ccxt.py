
from __future__ import annotations

import numpy as np


class BitcoinEnv:  # custom env
    def __init__(
        self,
        data_cwd=None,
        price_ary=None,
        tech_ary=None,

        time_frequency=15,
        start=None,
        mid1=172197,
        mid2=216837,
        end=None,
        initial_account=1e6,
        max_stock=1e2,
        transaction_fee_percent=1e-3,
        mode="train",
        gamma=0.99,
    ):
        self.stock_dim = 1
        self.initial_account = initial_account
        self.transaction_fee_percent = transaction_fee_percent
        self.max_stock = 1
        self.gamma = gamma
        self.mode = mode
        self.load_data(
            data_cwd, price_ary, tech_ary, time_frequency, start, mid1, mid2, end
        )
        
        # # ↓↓↓ 把原本硬寫的 state_dim 那幾行換成這段 ↓↓↓
        # self.price_dim = int(self.price_ary.shape[1])     # 通常是 1
        # self.tech_dim  = int(self.tech_ary.shape[1])      # 你的資料是 8
        # self.state_dim = self.price_dim + self.tech_dim + 2   # 帳戶 + 價格 + 技術 + 持倉
        # self.action_dim = 1
        # self.if_discrete = False
        # self.target_return = 10
        # self.max_step = int(self.price_ary.shape[0])
        # # 

        # reset
        self.day = 0
        self.initial_account__reset = self.initial_account
        self.account = self.initial_account__reset
        self.day_price = self.price_ary[self.day]
        self.day_tech = self.tech_ary[self.day]
        self.stocks = 0.0  # multi-stack

        self.total_asset = self.account + self.day_price[0] * self.stocks
        self.episode_return = 0.0
        self.gamma_return = 0.0
        self.initial_total_asset = 1000000 ## 新的
        
        """env information"""
        self.env_name = "BitcoinEnv4"
        self.state_dim = 1 + 1 + self.price_ary.shape[1] + self.tech_ary.shape[1]
        self.action_dim = 1
        self.if_discrete = False
        self.target_return = 10
        self.max_step = self.price_ary.shape[0]

    # 新增的
    def _scale_tech(self, tech_row: np.ndarray) -> np.ndarray:
        """
        依照你的技術指標順序做縮放：
        [macd, boll_ub, boll_lb, rsi_30, cci_30, dx_30, close_30_sma, close_60_sma]
        """
        K = tech_row.shape[0]
        scales = np.ones(K, dtype=np.float32) * (2**-15)  # 預設縮放較大數值的欄位
        if K > 0:
            scales[0] = 2**-1       # macd
        for i in (3, 4, 5):         # rsi_30, cci_30, dx_30
            if i < K:
                scales[i] = 2**-6
        return (tech_row * scales).astype(np.float32)

    def reset(
        self,
        *,
        seed=None,
        options=None,
    ) -> np.ndarray:
        self.day = 0
        self.day_price = self.price_ary[self.day]
        self.day_tech = self.tech_ary[self.day]
        self.initial_account__reset = self.initial_account  # reset()
        self.account = self.initial_account__reset
        self.stocks = 0.0
        self.total_asset = self.account + self.day_price[0] * self.stocks

        
        ## 舊的
        # normalized_tech = [
        #     self.day_tech[0] * 2**-1,
        #     self.day_tech[1] * 2**-15,
        #     self.day_tech[2] * 2**-15,
        #     self.day_tech[3] * 2**-6,
        #     self.day_tech[4] * 2**-6,
        #     self.day_tech[5] * 2**-15,
        #     self.day_tech[6] * 2**-15,
        # ]
        
        ## 新增的
        normalized_tech = self._scale_tech(self.day_tech)   # <<< 用全部技術欄位
       
        
        state = np.hstack(
            (
                self.account * 2**-18,
                self.day_price * 2**-15,
                normalized_tech,
                self.stocks * 2**-4,
            )
        ).astype(np.float32)
        info = {}
        
        return state, info

    def step(self, action) -> (np.ndarray, float, bool, None):
        #print("self.price_ary.shape", self.price_ary.shape)
        stock_action = action[0]
        executed_qty = 0.0
        decision = "hold"
        
        """buy or sell stock"""
        adj = self.day_price[0] # 當天股價（通常是一個 scalar）
        if stock_action < 0:
            # 負數代表「賣出」
            # 這裡限制賣出的數量，不能超過自己擁有的股票數量 + 部分資產轉換，且會將 stock_action 變成正數
            stock_action = max(
                0, min(-1 * stock_action, 0.5 * self.total_asset / adj + self.stocks)
            )
            # 賣出得到現金，扣掉交易手續費
            self.account += adj * stock_action * (1 - self.transaction_fee_percent)
            self.stocks -= stock_action
        elif stock_action > 0:
            # 正數代表「買入」
            # 最多能買到的股票數量 = 賬戶現金 / 當日價格
            max_amount = self.account / adj
            stock_action = min(stock_action, max_amount)
            # 扣掉現金（含手續費）
            self.account -= adj * stock_action * (1 + self.transaction_fee_percent)
            self.stocks += stock_action

        """update day"""
        # print('day = ', self.day)
        # print('self.price_ary.shape = ', self.price_ary.shape)
        # print('self.max_step = ', self.max_step)
        
        
        self.day += 1   ## 舊的
        self.day_price = self.price_ary[self.day]
        self.day_tech = self.tech_ary[self.day]
        done = (self.day + 1) == self.max_step  ## 舊的
 
        
        ## 舊的
        # normalized_tech = [
        #     self.day_tech[0] * 2**-1,
        #     self.day_tech[1] * 2**-15,
        #     self.day_tech[2] * 2**-15,
        #     self.day_tech[3] * 2**-6,
        #     self.day_tech[4] * 2**-6,
        #     self.day_tech[5] * 2**-15,
        #     self.day_tech[6] * 2**-15,
        # ]
        
        ## 新增的
        """技術指標正規化（避免數值範圍過大）"""
        normalized_tech = self._scale_tech(self.day_tech)
        
        """組合出下一個 state"""
        state = np.hstack(
            (
                self.account * 2**-18,
                self.day_price * 2**-15,
                normalized_tech,
                self.stocks * 2**-4,
            )
        ).astype(np.float32)

        """計算 reward"""
        next_total_asset = self.account + self.day_price[0] * self.stocks
        reward = (next_total_asset - self.total_asset) * 2**-16
        self.total_asset = next_total_asset  # 更新總資產
        
         # 使用 γ 折扣的回報累積（類似 return-to-go）
        self.gamma_return = self.gamma_return * self.gamma + reward
        if done:
            # episode 結束時，將折扣回報補進 reward
            reward += self.gamma_return
            self.gamma_return = 0.0
            # episode 的總績效（期末資產 / 初始資產）
            self.episode_return = next_total_asset / self.initial_account
        
        """回傳標準的 Gym step 五個值"""    
        terminated = done       # 單一 episodic 條件
        truncated = False       # 你沒有時間截斷就給 False
        info = {}
        
        return state, reward, terminated, truncated, info  # <<<< 關鍵：五個值

    def draw_cumulative_return(self, args, _torch) -> list:
        state_dim = self.state_dim
        action_dim = self.action_dim

        agent = args.agent
        net_dim = args.net_dim
        cwd = args.cwd

        agent.init(net_dim, state_dim, action_dim)
        agent.save_load_model(cwd=cwd, if_save=False)
        act = agent.act
        device = agent.device

        state = self.reset()
        episode_returns = list()
        episode_returns.append(1)
        btc_returns = list()  # the cumulative_return / initial_account
        with _torch.no_grad():
            for i in range(self.max_step):
                if i == 0:
                    init_price = self.day_price[0]
                btc_returns.append(self.day_price[i] / init_price)
                s_tensor = _torch.as_tensor((state,), device=device)
                a_tensor = act(s_tensor)  # action_tanh = act.forward()
                action = (
                    a_tensor.detach().cpu().numpy()[0]
                )  # not need detach(), because with torch.no_grad() outside
                state, reward, done, _ = self.step(action)

                episode_returns.append(self.total_asset / 1e6)
                if done:
                    break

        import matplotlib.pyplot as plt

        plt.plot(episode_returns, label="agent return")
        plt.plot(btc_returns, color="yellow", label="BTC return")
        plt.grid()
        plt.title("cumulative return")
        plt.xlabel("day")
        plt.xlabel("multiple of initial_account")
        plt.legend()
        plt.savefig(f"{cwd}/cumulative_return.jpg")
        return episode_returns, btc_returns

    def load_data(
        self, data_cwd, price_ary, tech_ary, time_frequency, start, mid1, mid2, end
    ):
        if data_cwd is not None:
            try:
                price_ary = np.load(f"{data_cwd}/price_ary.npy")
                tech_ary = np.load(f"{data_cwd}/tech_ary.npy")
            except BaseException:
                raise ValueError("Data files not found!")
        else:
            price_ary = price_ary
            tech_ary = tech_ary
        
        #print('load_data price_ary shape = ', price_ary.shape)
        #print('price_ary = ', price_ary)
        
        #n = price_ary.shape[0] ## 這行出錯
        if self.mode == "train":
            ## 新的
            self.price_ary = price_ary
            self.tech_ary = tech_ary
            
            ## 舊的
            # self.price_ary = price_ary[start:mid1]
            # self.tech_ary = tech_ary[start:mid1]
            # n = self.price_ary.shape[0]
            # x = n // int(time_frequency)
            # ind = [int(time_frequency) * i for i in range(x)]
            # self.price_ary = self.price_ary[ind]
            # self.tech_ary = self.tech_ary[ind]
        elif self.mode == "test":
            ## 新的
            self.price_ary = price_ary
            self.tech_ary = tech_ary
            ## 舊的
            # self.price_ary = price_ary[mid1:mid2]
            # self.tech_ary = tech_ary[mid1:mid2]
            # n = self.price_ary.shape[0]
            # x = n // int(time_frequency)
            # ind = [int(time_frequency) * i for i in range(x)]
            # self.price_ary = self.price_ary[ind]
            # self.tech_ary = self.tech_ary[ind]
        elif self.mode == "trade":
            self.price_ary = price_ary[mid2:end]
            self.tech_ary = tech_ary[mid2:end]
            n = self.price_ary.shape[0]
            x = n // int(time_frequency)
            ind = [int(time_frequency) * i for i in range(x)]
            self.price_ary = self.price_ary[ind]
            self.tech_ary = self.tech_ary[ind]
        else:
            raise ValueError("Invalid Mode!")

# 舊的
# from __future__ import annotations

# import numpy as np


# class BitcoinEnv:  # custom env
#     def __init__(
#         self,
#         data_cwd=None,
#         price_ary=None,
#         tech_ary=None,
#         time_frequency=15,
#         start=None,
#         mid1=172197,
#         mid2=216837,
#         end=None,
#         initial_account=1e6,
#         max_stock=1e2,
#         transaction_fee_percent=1e-3,
#         mode="train",
#         gamma=0.99,
#     ):
#         self.stock_dim = 1
#         self.initial_account = initial_account
#         self.transaction_fee_percent = transaction_fee_percent
#         self.max_stock = 1
#         self.gamma = gamma
#         self.mode = mode
#         self.load_data(
#             data_cwd, price_ary, tech_ary, time_frequency, start, mid1, mid2, end
#         )

#         # reset
#         self.day = 0
#         self.initial_account__reset = self.initial_account
#         self.account = self.initial_account__reset
#         self.day_price = self.price_ary[self.day]
#         self.day_tech = self.tech_ary[self.day]
#         self.stocks = 0.0  # multi-stack

#         self.total_asset = self.account + self.day_price[0] * self.stocks
#         self.episode_return = 0.0
#         self.gamma_return = 0.0

#         """env information"""
#         self.env_name = "BitcoinEnv4"
#         self.state_dim = 1 + 1 + self.price_ary.shape[1] + self.tech_ary.shape[1]
#         self.action_dim = 1
#         self.if_discrete = False
#         self.target_return = 10
#         self.max_step = self.price_ary.shape[0]

#     def reset(
#         self,
#         *,
#         seed=None,
#         options=None,
#     ) -> np.ndarray:
#         self.day = 0
#         self.day_price = self.price_ary[self.day]
#         self.day_tech = self.tech_ary[self.day]
#         self.initial_account__reset = self.initial_account  # reset()
#         self.account = self.initial_account__reset
#         self.stocks = 0.0
#         self.total_asset = self.account + self.day_price[0] * self.stocks

#         normalized_tech = [
#             self.day_tech[0] * 2**-1,
#             self.day_tech[1] * 2**-15,
#             self.day_tech[2] * 2**-15,
#             self.day_tech[3] * 2**-6,
#             self.day_tech[4] * 2**-6,
#             self.day_tech[5] * 2**-15,
#             self.day_tech[6] * 2**-15,
#         ]
#         state = np.hstack(
#             (
#                 self.account * 2**-18,
#                 self.day_price * 2**-15,
#                 normalized_tech,
#                 self.stocks * 2**-4,
#             )
#         ).astype(np.float32)
#         return state

#     def step(self, action) -> (np.ndarray, float, bool, None):
#         stock_action = action[0]
#         """buy or sell stock"""
#         adj = self.day_price[0]
#         if stock_action < 0:
#             stock_action = max(
#                 0, min(-1 * stock_action, 0.5 * self.total_asset / adj + self.stocks)
#             )
#             self.account += adj * stock_action * (1 - self.transaction_fee_percent)
#             self.stocks -= stock_action
#         elif stock_action > 0:
#             max_amount = self.account / adj
#             stock_action = min(stock_action, max_amount)
#             self.account -= adj * stock_action * (1 + self.transaction_fee_percent)
#             self.stocks += stock_action

#         """update day"""
#         self.day += 1
#         self.day_price = self.price_ary[self.day]
#         self.day_tech = self.tech_ary[self.day]
#         done = (self.day + 1) == self.max_step
#         normalized_tech = [
#             self.day_tech[0] * 2**-1,
#             self.day_tech[1] * 2**-15,
#             self.day_tech[2] * 2**-15,
#             self.day_tech[3] * 2**-6,
#             self.day_tech[4] * 2**-6,
#             self.day_tech[5] * 2**-15,
#             self.day_tech[6] * 2**-15,
#         ]
#         state = np.hstack(
#             (
#                 self.account * 2**-18,
#                 self.day_price * 2**-15,
#                 normalized_tech,
#                 self.stocks * 2**-4,
#             )
#         ).astype(np.float32)

#         next_total_asset = self.account + self.day_price[0] * self.stocks
#         reward = (next_total_asset - self.total_asset) * 2**-16
#         self.total_asset = next_total_asset

#         self.gamma_return = self.gamma_return * self.gamma + reward
#         if done:
#             reward += self.gamma_return
#             self.gamma_return = 0.0
#             self.episode_return = next_total_asset / self.initial_account
#         return state, reward, done, None

#     def draw_cumulative_return(self, args, _torch) -> list:
#         state_dim = self.state_dim
#         action_dim = self.action_dim

#         agent = args.agent
#         net_dim = args.net_dim
#         cwd = args.cwd

#         agent.init(net_dim, state_dim, action_dim)
#         agent.save_load_model(cwd=cwd, if_save=False)
#         act = agent.act
#         device = agent.device

#         state = self.reset()
#         episode_returns = list()
#         episode_returns.append(1)
#         btc_returns = list()  # the cumulative_return / initial_account
#         with _torch.no_grad():
#             for i in range(self.max_step):
#                 if i == 0:
#                     init_price = self.day_price[0]
#                 btc_returns.append(self.day_price[i] / init_price)
#                 s_tensor = _torch.as_tensor((state,), device=device)
#                 a_tensor = act(s_tensor)  # action_tanh = act.forward()
#                 action = (
#                     a_tensor.detach().cpu().numpy()[0]
#                 )  # not need detach(), because with torch.no_grad() outside
#                 state, reward, done, _ = self.step(action)

#                 episode_returns.append(self.total_asset / 1e6)
#                 if done:
#                     break

#         import matplotlib.pyplot as plt

#         plt.plot(episode_returns, label="agent return")
#         plt.plot(btc_returns, color="yellow", label="BTC return")
#         plt.grid()
#         plt.title("cumulative return")
#         plt.xlabel("day")
#         plt.xlabel("multiple of initial_account")
#         plt.legend()
#         plt.savefig(f"{cwd}/cumulative_return.jpg")
#         return episode_returns, btc_returns

#     def load_data(
#         self, data_cwd, price_ary, tech_ary, time_frequency, start, mid1, mid2, end
#     ):
#         if data_cwd is not None:
#             try:
#                 price_ary = np.load(f"{data_cwd}/price_ary.npy")
#                 tech_ary = np.load(f"{data_cwd}/tech_ary.npy")
#             except BaseException:
#                 raise ValueError("Data files not found!")
#         else:
#             price_ary = price_ary
#             tech_ary = tech_ary

#         n = price_ary.shape[0]
#         if self.mode == "train":
#             self.price_ary = price_ary[start:mid1]
#             self.tech_ary = tech_ary[start:mid1]
#             n = self.price_ary.shape[0]
#             x = n // int(time_frequency)
#             ind = [int(time_frequency) * i for i in range(x)]
#             self.price_ary = self.price_ary[ind]
#             self.tech_ary = self.tech_ary[ind]
#         elif self.mode == "test":
#             self.price_ary = price_ary[mid1:mid2]
#             self.tech_ary = tech_ary[mid1:mid2]
#             n = self.price_ary.shape[0]
#             x = n // int(time_frequency)
#             ind = [int(time_frequency) * i for i in range(x)]
#             self.price_ary = self.price_ary[ind]
#             self.tech_ary = self.tech_ary[ind]
#         elif self.mode == "trade":
#             self.price_ary = price_ary[mid2:end]
#             self.tech_ary = tech_ary[mid2:end]
#             n = self.price_ary.shape[0]
#             x = n // int(time_frequency)
#             ind = [int(time_frequency) * i for i in range(x)]
#             self.price_ary = self.price_ary[ind]
#             self.tech_ary = self.tech_ary[ind]
#         else:
#             raise ValueError("Invalid Mode!")
