---
title: 一觉醒来我回到了2016
date: 2026-11-29
description: 一觉醒来我回到了 2016 年，我的任务是为大语言模型（LLM）设计强化学习算法。
tags: 强化学习, 大模型后训练
lang: zh-CN
---

# 一觉醒来我回到了 2016：从 DQN 到 PPO（A3C，如何为大模型设计强化学习算法？

一觉醒来我回到了 2016 年，我的任务是**为大语言模型（LLM）设计强化学习算法。**

如果直接把 2016 年最火的深度强化学习工具箱——DQN——往大模型上套，会发生什么？为什么工业界最终没有走向“大模型版 DQN”，而是全面倒向了以 PPO 为代表的策略梯度路线？

我最近重新看了一下整个强化学习的发展史，我很想知道怎么自然的从Q-learning推导出今天的大模型的PPO路线，我以为Q- learning是鸡，他生了PPO这个蛋，最后才发现PPO也是一只鸡。

Q-learning和PPO(A3C)实际上走了完全不同的技术路线。强化学习的两大流派，底层确实就是监督学习里最经典的两类损失函数：  
- 策略梯度(PPO)路线（加权极大似然 / 交叉熵）：

$$\nabla_\theta J(\theta) = \mathbb{E}\Big[\underbrace{\nabla_\theta \log \pi_\theta(a \mid s)}_{\text{标准 MLE 梯度}} \cdot \underbrace{A(s, a)}_{\text{权重}}\Big]$$

- 值函数(Q-learning)路线（MSE 均方误差回归）：

$$L(\theta) = \frac{1}{2}\Big(\underbrace{r + \gamma \max_{a'} Q_{\theta^-}(s', a')}_{\text{回归目标 } y} - Q_\theta(s, a)\Big)^2$$
 但是当我以为值函数这个东西在大模型时代彻底死掉的时候，实际上感觉DPO也是某种意义上的大模型时代的DQN方法，更准确说是OREO这篇文章。

---
## 一、回到起点：强化学习的目标与值函数路线

一切都要从强化学习最根本的优化目标说起。给定一个策略 $\pi(a \mid s)$，智能体与环境交互产生一条轨迹 $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots)$，我们的终极目标是最大化**期望累计回报（Expected Cumulative Return）**：

$$J(\pi) = \mathbb{E}_{\tau \sim \pi}\left[\sum_{t=0}^{T-1} \gamma^t r_t\right]$$

其中 $\gamma \in [0, 1)$ 是折扣因子。

为了衡量在状态 $s$ 下采取动作 $a$ 到底“值多少钱”，我们先**不引入状态价值 $V(s)$**，而是直接定义最直观的**动作价值函数（Action-Value Function）** $Q^\pi(s, a)$：

$$Q^\pi(s, a) = \mathbb{E}_{\pi}\left[G_t \,\middle|\, s_t = s, a_t = a\right], \qquad G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k}$$

只要我们能算出最优动作价值函数 $Q^*(s, a) = \max_\pi Q^\pi(s, a)$，决策就会变得极其简单：在每个状态 $s$ 下，直接选分最高的动作 $a^* = \arg\max_a Q^*(s, a)$ 即可。

### 1.1 为什么不能只用蒙特卡洛（MC），而必须引入时序差分（TD）？

要估计 $Q(s, a)$，最朴素的方法是**蒙特卡洛（Monte Carlo, MC）**：完整跑完一整条轨迹，拿真实的整条轨迹累计回报 $G_t$ 当回归目标。MC 是**严格无偏**的，但它在长序列和随机环境里有一个致命缺陷——**估计方差太大**。

为了降方差，强化学习引入了核心假设——**马尔可夫性质（Markov Property）**：未来只依赖于当前状态 $s_{t+1}$，与过去的历史 $(s_t, a_t, r_t)$ 条件独立。基于马尔可夫假设，最优动作价值满足**贝尔曼最优方程（Bellman Optimality Equation）**：

$$Q^*(s_t, a_t) = \mathbb{E}_{r_t, s_{t+1} \sim P(\cdot \mid s_t, a_t)}\left[r_t + \gamma \max_{a' \in \mathcal{A}} Q^*(s_{t+1}, a')\right]$$

于是我们可以不再等整条轨迹结束，而是只往前走一步，用当前的估值 $\hat{Q}$ 去“自举（Bootstrapping）”，构造单步时序差分目标（TD Target）：

$$y_t^{\text{TD}} = r_t + \gamma \max_{a' \in \mathcal{A}} \hat{Q}(s_{t+1}, a')$$

**从统计学上，TD 到底是如何严格降低方差的？**

利用概率论中的**全方差公式（Law of Total Variance）**，我们可以把蒙特卡洛回报 $G_t = r_t + \gamma G_{t+1}$ 在给定 $(s_t, a_t)$ 下的条件方差精确拆解为两项：

$$\mathrm{Var}(G_t \mid s_t, a_t) = \underbrace{\mathrm{Var}\Big(\mathbb{E}\big[G_t \mid s_t, a_t, r_t, s_{t+1}\big] \,\Big|\, s_t, a_t\Big)}_{\text{单步转移与即时奖励的方差}} + \underbrace{\mathbb{E}\Big[\mathrm{Var}\big(G_t \mid s_t, a_t, r_t, s_{t+1}\big) \,\Big|\, s_t, a_t\Big]}_{\text{后续轨迹累积的条件方差}}$$

在**马尔可夫假设**下，后续回报 $G_{t+1}$ 仅依赖于 $s_{t+1}$。假设我们处于最优策略 $\pi^*$ 且估值准确，那么第一项里的条件期望恰好就是理想的单步 TD 目标：

$$\mathbb{E}\big[G_t \mid s_t, a_t, r_t, s_{t+1}\big] = r_t + \gamma \mathbb{E}_{\pi^*}[G_{t+1} \mid s_{t+1}] = r_t + \gamma \max_{a'} Q^*(s_{t+1}, a') = y_t^{\text{TD}^*}$$

因此，MC 目标与理想单步 TD 目标的方差差值是一个**严格非负的量**：

$$\mathrm{Var}(G_t \mid s_t, a_t) - \mathrm{Var}(y_t^{\text{TD}^*} \mid s_t, a_t) = \gamma^2 \mathbb{E}_{s_{t+1}}\Big[\mathrm{Var}(G_{t+1} \mid s_{t+1})\Big] \ge 0$$

从量级上看，这个差距非常直观：
* 若每步奖励的方差有界 $\mathrm{Var}(r_t) \le \sigma_r^2$（且各步噪声不相关），经过 $H$ 步后，MC 回报的方差会一路累积到 $\sum_{k=0}^{H-1} \gamma^{2k}\sigma_r^2 = \frac{1-\gamma^{2H}}{1-\gamma^2}\sigma_r^2$；在最坏情况下（奖励有界 $|r_t| \le R_{\max}$），由 Popoviciu 不等式，MC 方差上界可达 $\frac{R_{\max}^2}{(1-\gamma)^2}$。
* 而单步 TD 目标直接把 $s_{t+1}$ 之后所有未来轨迹的随机性折叠进了一个确定的函数值里，只保留了单步环境转移的方差。

**天下没有免费的午餐：** 现实中我们没有真值 $Q^*$，只能用近似估计 $\hat{Q}$ 代替。这就在 TD 目标里引入了**自举偏差（Bootstrapping Bias）**——如果 $\hat{Q}$ 还没训准，TD 是在“用错误的估计去教错误的估计”。

### 1.2 从 Q-learning 到 DQN：神经网络带来的“致命三元组”

把单步 TD 写成回归更新，就得到了经典的 **Q-learning**；而把表格换成深度神经网络 $Q_\theta(s, a)$，用均方误差（MSE）做回归拟合，就得到了 2016 年最耀眼的 **DQN**：

$$\mathcal{L}_{\text{DQN}}(\theta) = \frac{1}{2} \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}} \left[ \left( r + \gamma \max_{a' \in \mathcal{A}} Q_{\theta^-}(s', a') - Q_\theta(s, a) \right)^2 \right]$$

注意，DQN 并不是简单的“把 Q 表换成神经网络”。表格型 Q-learning 在 $L_\infty$ 范数下是严格压缩映射，数学上保证收敛；但 DQN 同时集齐了强化学习里的**致命三元组（Deadly Triad）**：**函数近似（神经网络参数耦合） + 自举（TD） + 离策略（Off-policy）**，更新算子不再保证压缩，训练极易发散。

为此，DQN 不得不打上两个工程补丁：**目标网络（Target Network, $\theta^-$）**用来固定回归目标，**经验回放池（Experience Replay, $\mathcal{D}$）**用来打散连续帧之间的时间相关性。

---

## 二、On-policy vs. Off-policy：自然引出 SARSA 与 $\text{TD}(\lambda)$

### 2.1 Q-learning 与 SARSA：对待探索的两种态度

Q-learning 的更新目标里写死了 $\max_{a'} Q(s', a')$，这意味着它的**目标策略 $\pi$ 是 100% 确定性的纯贪婪策略**。如果强行让采样策略 $\mu$ 也等于纯贪婪，智能体就会彻底丧失探索能力。

为了探索，值函数路线通常外挂 **$\epsilon$-贪婪（$\epsilon$-greedy）**：以 $1-\epsilon$ 的概率选当前最大值，以 $\epsilon$ 的概率均匀随机选动作。此时两条分岔路就出现了：

1. **Q-learning（Off-policy，$\mu \neq \pi$）：**
   * 采样用 $\mu = \epsilon\text{-greedy}$，更新用 $\max_{a'} Q(s', a')$。
   * 它把 $\epsilon$-贪婪当成纯外挂，学的是“假设以后绝不乱走”的最优价值 $Q^*$。哪怕它是实时交互（Online）的，只要 $\epsilon > 0$（或者用了经验回放池），它依然是严格的 **Off-policy**。
2. **SARSA（On-policy，$\mu = \pi$）：**
   * 采样用 $\mu = \epsilon\text{-greedy}$，更新时**直接用下一步实际按 $\epsilon$-贪婪抽出来的动作 $a'$**：
     $$y_t^{\text{SARSA}} = r_t + \gamma Q(s_{t+1}, a_{t+1})$$
   * 它把探索风险老老实实写进了估值里，学的是“带着 $\epsilon$ 乱走”的真实策略价值 $Q^{\pi_\epsilon}$。因为采样和评估完全是同一个策略，SARSA 是严格的 **On-policy** 算法。

### 2.2 $\text{TD}(\lambda)$ 的本质：用增加方差的代价，减少自举偏差

前面提到，单步 $\text{TD}(0)$ 方差极低，但自举偏差大；蒙特卡洛（MC）无偏，但方差极大。有没有办法在两者之间平滑插值？这就是 **$\text{TD}(\lambda)$**。

对于 $n$ 步回报：
$$G_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n \hat{Q}(s_{t+n}, a_{t+n})$$

假设当前的价值近似误差满足 $\|\hat{Q} - Q^\pi\|_\infty \le \epsilon_Q$，那么 $n$ 步回报的自举偏差上界会随步数 $n$ 呈指数衰减：

$$\Big|\mathbb{E}\big[G_t^{(n)} \mid s_t, a_t\big] - Q^\pi(s_t, a_t)\Big| \le \gamma^n \epsilon_Q$$

$\text{TD}(\lambda)$ 对所有步数的 $n$-step 回报做指数加权平均：
$$G_t^\lambda = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} G_t^{(n)}, \qquad \lambda \in [0, 1]$$

把上述偏差界代入加权求和，可以得到一个极其干净的统计学结论——$\text{TD}(\lambda)$ 的**最坏自举偏差上界**为：

$$\Big|\mathbb{E}\big[G_t^\lambda \mid s_t, a_t\big] - Q^\pi(s_t, a_t)\Big| \le (1-\lambda)\sum_{n=1}^{\infty} \lambda^{n-1} \gamma^n \epsilon_Q = \frac{(1 - \lambda)\gamma}{1 - \gamma\lambda} \epsilon_Q$$

对其关于 $\lambda$ 求导可知导数恒负（$\frac{\gamma - 1}{(1 - \gamma\lambda)^2} < 0$）：
* 当 $\lambda = 0$ 时，退化为 $\text{TD}(0)$，偏差上界为 $\gamma \epsilon_Q$，方差最小；
* 当 $\lambda$ 增大时，**最坏自举偏差严格单调递减**（直至 $\lambda \to 1$ 退化为无偏的 MC），而引入的真实轨迹步数越多，**采样方差随之上升**。

因此要特别明确一点：**相比于 $\text{TD}(0)$，引入 $\text{TD}(\lambda)$（调大 $\lambda$）的核心目的不是降方差，而是减少自举偏差**（把更远处的真实奖励信号更快地拉回来，冲淡单步自举的估值误差）。

### 2.3 为什么 $\text{TD}(\lambda)$ 与 On/Off-policy 死死绑定？

理解了 On-policy 和 Off-policy，你瞬间就能明白为什么我们常看到 **$\text{SARSA}(\lambda)$** 和 **PPO 里的 GAE**，却很少在 **Q-learning / DQN** 里看到标准 $\text{TD}(\lambda)$：

* **$\lambda = 0$（单步）几乎免疫 Off-policy：** Q-learning 的单步目标 $r_t + \gamma \max_{a'} Q(s_{t+1}, a')$ 中，$(r_t, s_{t+1})$ 完全由环境物理规律决定，而下一步直接取 $\max$，**行为策略 $\mu$ 全程没有插手目标值的计算**。
* **一旦 $\lambda > 0$（往后看多步），行为策略 $\mu$ 立刻介入：** 后续的 $r_{t+1}, r_{t+2}, \dots$ 是由 $\mu$ 一步步走出来的。
  * 在 **On-policy（如 $\text{SARSA}(\lambda)$）** 中，$\mu = \pi$，后续奖励本来就是目标策略自己走出来的，直接用 $\text{TD}(\lambda)$ 没有任何分布失配。
  * 在 **Off-policy（如 Q-learning）** 中，$\mu \neq \pi^*$。只要 $\mu$ 在 $t+1$ 步触发了一次 $\epsilon$ 探索乱走，后面的奖励就被“污染”了。如果强行乘上多步**重要性采样比率** $\prod_{k=t+1}^{t+n-1} \frac{\pi^*(a_k \mid s_k)}{\mu(a_k \mid s_k)}$ 来修正，不仅连乘会导致**方差指数级爆炸**，而且由于 $\pi^*$ 是确定性的，只要走错一步比率就直接归零（这也是为什么 Watkins's $Q(\lambda)$ 一旦遇到非贪婪探索就必须把资格迹一刀切断，而深度 RL 里的 Retrace($\lambda$) 不得不把每步比率强行截断在 $1$ 以内）。

---

## 三、把 DQN 搬到大模型上：为什么直接撞死？

现在我们回到 2016 年的起点，试着把 DQN 这套值函数方法直接搬到大语言模型（LLM）上。在这里，状态 $s_t = (x, y_{1:t-1})$ 是已经生成的文本前缀，动作 $a_t \in \mathcal{V}$ 是词表里的下一个 token。

这一套照搬下来，会立刻撞上四堵无法逾越的硬墙：

### 1. 10 万维动作空间下的最大值偏差（Maximization Bias）灾难

Atari 游戏只有 4～18 个动作，而现代大模型的词表大小高达 $K = |\mathcal{V}| \approx 10^5$。

假设在状态 $s'$ 下，所有 $K$ 个动作的真实价值完全相等且都为 $0$（$Q^*(s', a') = 0$），但神经网络的拟合估值带有零均值独立高斯噪声 $\hat{Q}(s', a') = \epsilon_{a'} \sim \mathcal{N}(0, \sigma^2)$。由于 $\max$ 是凸函数，由 **Jensen 不等式**必然存在正向过估计：

$$\mathbb{E}\left[\max_{a' \in \mathcal{V}} \hat{Q}(s', a')\right] \ge \max_{a' \in \mathcal{V}} \mathbb{E}\left[\hat{Q}(s', a')\right] = 0$$

由高斯极值分布理论，$K$ 个独立同分布高斯变量最大值的期望渐近满足（且严格受此上界约束）：

$$\mathbb{E}\left[\max_{1 \le i \le K} \epsilon_i\right] \sim \sigma \sqrt{2 \ln K}$$

直接代入数字对比：
* **Atari 游戏（$K = 4$）：** 最大值偏差期望大约是 $1.03\,\sigma$。
* **大语言模型（$K = 10^5$）：** $\sqrt{2 \ln(10^5)} \approx 4.80$，最大值偏差期望直接飙升到 **$4.4\,\sigma \sim 4.8\,\sigma$**。

更致命的是，在任意一个文本前缀下，词表里 99.9% 的 token 从未在训练数据中出现过（OOD 动作），它们的估值纯属神经网络的随机外推（噪声 $\sigma$ 极大）。DQN 的 $\max_{a'}$ 会像磁铁一样，精准挑中那个随机噪声飘得最高的乱码 token，再通过几百步长序列的自举滚雪球，估值瞬间发散崩盘。

### 2. $\epsilon$-贪婪采样彻底失效：覆盖不了组合空间，更覆盖不了语义空间

在 Atari 里触发 $\epsilon$ 随机按一下手柄，大不了角色往左走一步；但在大模型里，词表有 $10^5$ 个词，序列长几百个 token：
* **组合空间覆盖率趋近于 0：** 均匀随机采样在 $10^{5L}$ 的空间里根本摸不到有效路径。
* **更致命的是偏离了“合理语义空间”：** 语言分布在极其稀疏的低维语义流形上。在 10 万个词里均匀随机抽一个词，99.99% 的概率抽到的是语法崩坏、语义断裂的乱码。用 $\epsilon$-贪婪去探索大模型，几乎全是在垃圾堆里做无用功。

### 3. 大模型天生就是一个极好的策略模型

这是大模型与 Atari 游戏最本质的起点差异：经过万亿 token 预训练和 SFT 之后，LLM 本身已经是一个高度校准的概率分布 $\pi_{\text{SFT}}(a \mid s)$——它知道在当前语境下，哪几个候选词是通顺合理的，哪些词的概率应该趋近于 $0$。

* 如果硬套 DQN，你必须把预训练好的概率分布语义全部打碎，强行把输出层改造成预测未来标量回报的回归头，不仅丢失了先验，而且微小的 $Q$ 值抖动就会通过 $\arg\max$ 引发策略剧烈跳变（直接吐乱码）。
* 与其丢掉现成的绝佳策略去从头学一个摇摇欲坠的 $Q$ 函数，不如**顺着概率分布直接优化策略本身**。

### 4. 前缀树结构 + 终局稀疏奖励

Atari 的状态空间是有环、高重合的图，轨迹反复汇合，TD 能吃到“轨迹拼接”的红利；而大模型的状态是完整前缀 $s_t = (x, y_{1:t-1})$，是一棵**严格发散的树**，几乎没有两条轨迹会撞到同一个中间前缀，再加上奖励往往只在句尾给出，单步 TD 自举不仅省不下方差，反而层层放大拟合误差。

---

## 四、转向策略梯度：引入 $V(s)$ 与 PPO

放弃值函数回归后，我们转向另一条平行演进的路线：**策略梯度（Policy Gradient）**。

如果说 DQN 的底层是监督学习里的 **MSE 回归**，那么策略梯度的底层就是**加权极大似然估计（Weighted MLE）**：直接参数化策略分布 $\pi_\theta(a \mid s)$，对期望累计回报 $J(\theta)$ 求导：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} \underbrace{\nabla_\theta \log \pi_\theta(a_t \mid s_t)}_{\text{标准 MLE 梯度}} \cdot Q^{\pi_\theta}(s_t, a_t)\right]$$

这条路线完美避开了 DQN 的所有死穴：
* **没有 $\max_{a'}$ 操作**：训练时只对当前策略实际采样出来的 token 算梯度，99,900 多个冷门乱码 token 根本没有机会靠噪声作妖。
* **探索自带语义结构**：直接按 $\pi_\theta(\cdot \mid s)$ 采样，探索天然集中在合理候选词里，并且能无缝用 $\pi_{\text{SFT}}$ 初始化、加 KL 散度约束防止语言崩塌。
* **天然 On-policy**：策略本身带随机性，不需要外挂 $\epsilon$-贪婪，天然支持多步 $\text{TD}(\lambda)$。

### 4.1 策略梯度的新麻烦：为什么此时必须引入 $V(s)$？

走上策略梯度后，我们立刻撞上了第一个大问题：**梯度采样方差爆炸**。

假设在状态 $s$ 下，只有两个动作 $a_1, a_2$，真实价值分别是 $Q(s, a_1) = 1001$ 和 $Q(s, a_2) = 999$。如果直接拿 $Q$ 乘对数概率梯度：
* 采到 $a_1$ 时，梯度猛推 $a_1$ 的概率（权重 $+1001$），同时因为概率之和必须为 $1$，顺带把 $a_2$ 往死里踩；
* 下一轮采到 $a_2$ 时，梯度又以 $+999$ 的权重猛推 $a_2$，反过来把 $a_1$ 往死里踩。

明明两个动作的差距只有 $+1$ 和 $-1$，梯度却因为 $1000$ 这个巨大的公共底数在 $\pm 500$ 之间剧烈左右互搏。

**从理论上看，减去 $V(s)$ 根本不是生硬的工程补丁，而是极其自然的“零空间正交投影”。**

因为概率分布满足归一化约束 $\sum_a \pi_\theta(a \mid s) = 1$，两边对 $\theta$ 求导必然有：

$$\sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) = 0$$

这意味着**任何只与状态有关、与动作无关的基线函数 $b(s)$，在期望上对策略梯度的贡献严格为 $0$**：

$$\mathbb{E}_{a \sim \pi_\theta}\Big[\nabla_\theta \log \pi_\theta(a \mid s) \cdot b(s)\Big] = b(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) = 0$$

把动作价值向量 $Q(s, \cdot)$ 做正交分解：
$$Q(s, \cdot) = \underbrace{V(s) \cdot \mathbf{1}}_{\text{落在梯度零空间，对真梯度贡献为 } 0} + \underbrace{A(s, \cdot)}_{\text{真正驱动策略提升的因果优势}}$$

在精确期望里，$V(s)$ 本就自动抵消；但在单样本采样下，正交性被破坏，$V(s)$ 会漏出来把梯度放大千倍。所以引入状态价值函数 $V(s) = \mathbb{E}_{a \sim \pi}[Q(s, a)]$ 作为基线，定义**优势函数（Advantage Function）**：

$$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$$

这一步把“走到状态 $s$ 的沉没红利（$1000$）”剥离出去，只把动作真正多赚或少赚的因果贡献（$+1$ 和 $-1$）算在动作头上。更深一步，强化学习底层的**性能差异引理（Performance Difference Lemma）**也直接证明了策略提升的原生主角本来就是 $A^\pi(s,a)$：

$$J(\pi') - J(\pi) = \frac{1}{1-\gamma} \, \mathbb{E}_{s \sim d^{\pi'},\, a \sim \pi'(\cdot \mid s)}\Big[A^\pi(s, a)\Big]$$

引入专门拟合 $V_\phi(s)$ 的 Critic 网络，再结合前文讲过的 On-policy $\text{TD}(\lambda)$ 思想来构造优势估计（即 **GAE, Generalized Advantage Estimation**），就构成了现代 **Actor-Critic** 的核心骨架：

$$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}, \qquad \delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$$

### 4.2 一个绕不过去的灵魂拷问：Actor 都用 MLE 了，为什么 Critic 却用 MSE？这不对称啊！

写到这里，很多对数学美感有洁癖的读者（包括我自己）心里都会咯噔一下：**我们明明已经选择了极大似然（MLE）路线来训策略 $\pi_\theta$，结果为了给它算基线，又塞进来一个用均方误差（MSE）拟合的 $V_\phi(s)$。一边是交叉熵/MLE，一边是 MSE，这不是强行缝合、破坏了对称性吗？**

其实，把统计学和现代深度 RL 的最新进展拆开来看，这个“不对称”的疙瘩可以从三个层面彻底解开：

1. **第一层：从统计学看，MSE 本身就是高斯分布下的 MLE**
   两者在概率论底层其实**完全对称，都是 MLE**，只不过分布族不同：
   * **Actor（离散分类分布的 MLE）：** 策略输出的是离散词表上的 Categorical 分布，其负对数似然就是交叉熵（加权后即策略梯度）。
   * **Critic（连续高斯分布的 MLE）：** 假设状态回报服从以 $V_\phi(s)$ 为均值的高斯分布 $G_t \mid s_t \sim \mathcal{N}(V_\phi(s_t), \sigma^2)$，最大化对数似然等价于最小化：
     $$-\log p_\phi(G_t \mid s_t) = \frac{\big(G_t - V_\phi(s_t)\big)^2}{2\sigma^2} + \text{const}$$
     这正是 **MSE**。而且从决策论来说，$L_2$ 损失的唯一贝叶斯最优解恰好就是条件期望 $\mathbb{E}[G_t \mid s_t] = V^\pi(s_t)$——这与值函数的数学定义严丝合缝。

2. **第二层：两者承担的物理角色不同**
   * Actor 做的是**控制与决策优化（Control）**：它需要维护一个概率分布来分配动作权重。
   * Critic 做的是**标量期望回归（Estimation）**：它不需要做决策，只需要给 Actor 提供一个精准的标量裁判分。

3. **第三层（现代 RL 的彩蛋）：学术界真的把 Critic 也改成交叉熵 MLE 了！**
   你的直觉其实非常超前——近年来深度强化学习发现，**用 MSE 训神经网络 Critic 在尺度放大时确实存在梯度不稳定、对离群回报敏感的硬伤**。
   在 ICML 2024 的著名工作 *《Stop Regressing: Training Value Functions via Classification for Scalable Deep RL》*（HL-Gauss）以及分布式强化学习（Distributional RL, 如 C51）中，研究者把连续的价值区间离散化成若干个桶（Bins），直接用**分类交叉熵（Categorical Cross-Entropy MLE）**去训练价值网络 $V_\phi(s)$，推理时再对桶中心求期望还原出标量 $V(s)$。
   实验表明，把 Critic 的 MSE 换成交叉熵 MLE 后，不仅形式上与 Actor 彻底对称，在大型神经网络上的扩展性、抗噪能力和最终性能都显著超越了传统 MSE 回归。

### 4.3 PPO：用可控的微小偏差，换取极低方差与数据复用

有了 Actor-Critic 和 GAE，最后一个工程瓶颈是**样本效率**：纯 On-policy 算法每更新一步梯度，手里采出来的轨迹就作废了，必须重新与环境交互，在大模型上成本太高。

如果我想把同一批刚采出来的轨迹复用 3～4 个 epoch，第 1 次梯度更新后 $\pi_\theta$ 就不再等于采样时的 $\pi_{\text{old}}$ 了（滑入了轻度 Off-policy）。此时 **PPO（Proximal Policy Optimization）** 做了一个极其聪明的权衡：

1. **算 GAE 时保持严格 On-policy：** 趁着策略还没更新，先用 $\pi_{\text{old}}$ 一次性算完所有步的 $\hat{A}_t$，彻底避开多步 Off-policy 的分布失配。
2. **更新策略时只乘“单步”重要性采样比率，直接忽略状态分布偏移：**
   $$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[\min\Big(r_t(\theta)\hat{A}_t,\; \mathrm{clip}\big(r_t(\theta), 1-\epsilon, 1+\epsilon\big)\hat{A}_t\Big)\right], \qquad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}$$

注意这里背后藏着一次经典的**偏差-方差交易**：
* 如果为了严格无偏，去连乘历史每一步的重要性采样比率 $\prod_{k=0}^t r_k(\theta)$ 来修正状态访问分布 $d^{\pi_\theta}(s)$ 的偏移，梯度方差会随序列长度呈指数级爆炸。
* PPO 干脆**只保留当前单步比率 $r_t(\theta)$**，把方差压到极低；代价是引入了忽略状态分布偏移的**偏差**。
* 为什么敢这么干？因为 TRPO 的局部近似定理证明了：在 $\theta = \theta_{\text{old}}$ 处，这个代理目标与真实目标 $J(\pi_\theta)$ 的**函数值和一阶梯度严格相等**（偏差为 0）。只要用 `clip` 把 $\pi_\theta$ 死死按在 $\pi_{\text{old}}$ 附近，状态分布偏移带来的偏差就是可控的二阶小量；一旦训满几个 epoch 偏离变大，立刻扔掉旧数据重新采样。

---
## 五、杀回来的值函数路线：为什么说 DPO 本质上是大模型版的 DQN？

读完前四节，看起来值函数路线（DQN）在大模型时代已经彻底出局，工业界全面倒向了策略梯度（PPO）。但如果拉高视角回头看，**DPO（Direct Preference Optimization）在某种意义上就是换了一身马甲杀回来的“大模型版 DQN”**。它保留了 Q-learning“不沿策略梯度慢慢爬坡，而是直接写下全局最优方程去拟合最优解”的内核，只是针对第三节撞死的几堵硬墙，给原生 DQN 动了三刀精准的手术。

### 5.1 第一刀：用 KL 正则换掉硬 $\max$，打通“策略 $\leftrightarrow$ 优势”的双射

原生 DQN 的硬 $\max$ 在大模型上有两重死穴：除了第三节讲过的 10 万词表最大值过估计外，还有一个更隐蔽的数学限制——**硬 $\arg\max$ 没有双射（不可逆）**。

DQN 选动作时只把概率 $1$ 给得分最高的那个动作，其余动作不管只差 $0.01$ 分还是差 $100$ 分，概率全是 $0$。这种“非 1 即 0”的一刀切只保留了“谁是第一名”，把其他动作之间的分差信息全丢光了，导致你**无法从最优策略 $\pi^*$ 反向还原出优势函数 $Q^* - V^*$**，也就没法借壳语言模型 $\pi_\theta$ 来省掉显式的 $Q$ 网络。

DPO 在优化目标里加上了相对参考模型 $\pi_{\text{ref}}$ 的 KL 散度约束，把标准贝尔曼最优方程升级为 **Soft Bellman 方程**。这一刀同时带来两个质变：

1. **治好了硬 $\max$ 过估计**：硬 $\max$ 变成了带先验概率 $\pi_{\text{ref}}$ 加权的软最大值（LogSumExp），冷门乱码 token 的先验趋近于 $0$，直接被屏蔽出局，同时也保住了预训练语言分布。
2. **建立了可逆双射**：最优策略不再是非 1 即 0，而是平滑的指数形式：
   $$\pi^*(a \mid s) = \pi_{\text{ref}}(a \mid s)\exp\!\left(\frac{Q^*(s, a) - V^*(s)}{\beta}\right)$$
   由于 $\exp$ 与 $\log$ 严格单调且可逆，两边取对数就能从策略无损反推出优势函数：
   $$Q^*(s_t, a_t) - V^*(s_t) = \beta \log \frac{\pi^*(a_t \mid s_t)}{\pi_{\text{ref}}(a_t \mid s_t)}$$
   语言模型 $\pi_\theta$ 本身，直接就成了隐式的最优优势网络。

### 5.2 第二刀：借“单轮确定性转移 + $\gamma = 1$”首尾相消，拆掉单步 TD 自举

解决了硬 $\max$，还剩下第一节提到的“致命三元组”——单步 TD 自举带来的发散风险。

在**单轮文本生成**这个特定 MDP 里，状态是已生成前缀 $s_t = (x, y_{<t})$，动作是下一个 token $a_t = y_t$。注意，生成时的采样随机性属于**策略 $\pi$ 的随机**，而不属于**环境转移 $P$ 的随机**——只要 token 选定，下一状态 $s_{t+1}$ 就是确定的字符串拼接（$100\%$ 确定性转移），且通常不打折扣（$\gamma = 1$）。

把每一步的 Soft Bellman 方程两边同时减去 $V^*(s_t)$：

$$\underbrace{Q^*(s_t, a_t) - V^*(s_t)}_{\text{左边}} = \underbrace{r_t + V^*(s_{t+1}) - V^*(s_t)}_{\text{右边}}$$

将整条轨迹从 $t = 1$ 到 $T$ 累加起来，最关键的变化出现了：

* **看等号右边（消掉未来状态价值）**：因为转移确定（没有对次态的期望 $\mathbb{E}_{s'}$）且 $\gamma = 1$，中间所有的 $V^*(s_2), \dots, V^*(s_T)$ 像多米诺骨牌一样**首尾相消**，只剩下整句总奖励减起点价值 $R(x, y) - V^*(x)$（其中 $R(x, y) = \sum_{t=1}^T r_t$，终局 $V^*(s_{T+1}) = 0$）。
* **看等号左边（双射才是胜负手）**：原生 DQN 哪怕放进同一个确定性环境里，因为没有双射，左边依然只能原封不动挂着 $\sum_t \big(Q^*(s_t, a_t) - \max_a Q^*(s_t, a)\big)$，既甩不掉中间的 $V^*$ 也甩不掉硬 $\max$；而 DPO 凭借 5.1 节的 KL 双射，直接把左边一整块打包替换成了纯策略对数比之和：
  $$\sum_{t=1}^T \beta \log \frac{\pi^*(y_t \mid s_t)}{\pi_{\text{ref}}(y_t \mid s_t)} = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = R(x, y) - V^*(x)$$

这一步把所有中间状态价值 $V^*(s_t)$ 和单步 TD 自举折叠得一干二净，正好也契合第三节提到的大模型“前缀树”结构：既然树状空间本来就吃不到 TD 的轨迹拼接红利，不如顺水推舟退回轨迹级，直接拆掉致命三元组。

### 5.3 第三刀：从 MSE 到 BCE——同一套最优方程在不同反馈下的投影

得到轨迹级最优方程 $\beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + V^*(x) = R(x, y)$ 后，最终长出哪种监督学习 Loss，完全取决于数据里给的是什么格式的奖励反馈：

* **有标量真值奖励 $R(x, y)$（如数学、代码验证器的 $0/1$ 分）$\implies$ MSE 回归（DRO / OREO）**：
  既然有确切的标量目标，直接显式配一个价值网络 $V_\phi(x)$ 对上述方程做均方误差回归即可：
  $$\mathcal{L}_{\text{MSE}}(\theta, \phi) = \mathbb{E}_{(x, y)}\left[\left(\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + V_\phi(x) - R(x, y)\right)^2\right]$$
  这正是 **DRO** 和 **OREO** 的核心做法（OREO 进一步在每个中间步 $t$ 到句尾都做一次首尾相消的 MSE 回归，用来保住细粒度信用分配——这也是为什么开篇说，更贴近大模型版 Soft DQN 原貌的其实是 OREO）。
* **只有人类成对偏好 $(x, y_w, y_l)$、没有标量分数 $\implies$ 成对作差 + BCE（DPO）**：
  传统 RLHF 偏好数据只告诉你“$y_w$ 比 $y_l$ 好”，没有绝对分数 $R(x, y)$，写不出 MSE 的回归真值。DPO 干脆把两条回复的方程相减——**连唯一剩下的起点状态价值 $V^*(x)$ 也在代数上精确抵消了**，零成本省掉了整个 Critic 网络——再套进 Bradley-Terry 模型做成**二分类交叉熵（BCE）**：
  $$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

呼应 4.2 节的统计学视角：MSE（高斯假设）与 BCE（伯努利假设）并不是两条路线的分裂，而是同一套值函数最优方程在不同反馈形态下的自然投影。

### 5.4 同源的宿命：离线拟合逃不开的 OOD 偏移

正因为 DPO 与 DQN 骨子里同属“离线/离策略直接拟合最优方程”的值函数路线，它们最终也撞上了完全同源的瓶颈——**分布外（OOD）失控**。

* **DQN 是烈性发作**：硬 $\max$ 主动挑中 OOD 乱码噪声，叠加自举直接发散爆炸。
* **DPO 是温和发作**：在离线数据上压低差回复 $y_l$ 时，由于概率之和必须为 $1$，概率质量被迫泄漏到训练集之外的 OOD 区域，引发好差样本概率同时下跌（Likelihood Displacement）。

也正因如此，为了治好离线 OOD 偏移的尾巴，工业界又把 DPO 改造成了每轮用当前策略在线重采样的 **Online / Iterative DPO**——兜兜转转十年，两条原本分道扬镳的路线，最终在大模型后训练的浪潮里完成了合流。

---
## 六、尾声：一觉睡回 2026，历史是个圆

站在 2016 年往后看十年，这场路线之争的余波至今还在大模型后训练领域回荡：

* **2016 $\to$ 2022（DQN 退场，PPO 登基）：** 因为 10 万词表的 $\max$ 过估计、$\epsilon$-贪婪探索失效以及预训练策略先验，原生 DQN 在大模型上彻底出局，PPO 成为 RLHF 时代的标准范式。
* **2024 $\to$ 2025（GRPO 兴起，Critic 退潮）：** 在数学、代码等短/中序列可验证任务上，大家发现大模型前缀空间太复杂，Critic 很难训准还占一半显存，于是以 GRPO / RLOO 为代表的方法干脆扔掉 Critic，退回“组内蒙特卡洛均值做基线”的纯策略梯度。
* **2025 $\to$ 2026（长序列与 Agent 崛起，PPO 回归）：** 当任务拉长到几千 token 的长思维链（Long-CoT）和几十步交互的多轮 Agent 时，GRPO 缺乏细粒度信用分配、长序列方差爆炸的短板暴露无遗。随着 **VC-PPO**、**VAPO** 等工作通过“Critic 预热（Value Pretraining）”和“解耦/长度自适应 GAE（Critic 用 $\lambda=1.0$ 消偏差、Actor 用较小 $\lambda$ 控方差）”修好了长序列训练崩溃的病根，带 Critic 的 PPO 再次成为复杂长程任务的利器。

从 2016 到 2026，算力翻了无数倍，模型大了几万倍，但强化学习底层那几个永恒的矛盾——**偏差与方差的权衡、On-policy 与 Off-policy 的边界、探索与利用的张力、估值与决策的协同**——从来没有变过。
