# Phase IX | Reinforcement learning

Run from the repository root in a fresh Python 3.12 environment. The examples run on CPU without external environments, pretrained weights or a hosted tracking service.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-rl.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -m unittest discover -s reinforcement_learning/tests -v
python -m reinforcement_learning.run --track
sqlite3 outputs/ix/runs.db < reinforcement_learning/compare.sql
Rscript reinforcement_learning/check.R
```

For a larger experiment use a separate output folder.

```sh
python -m reinforcement_learning.run --seeds 7 12 31 52 83 --episodes 500 --steps 2000 --out outputs/ix_long
```

## What to compare

| Task | Methods | Measurement |
|---|---|---|
| Courier | Backward induction, Q-learning, SARSA, Monte Carlo control, Dyna-Q, fitted transition table | Discounted five-stop return, higher is better |
| Courier neural agents | PyTorch DQN, Double DQN, dueling DQN and REINFORCE. Stable-Baselines3 PPO and A2C | Same evaluation routes |
| Courier offline agents | Behavioral cloning (BC) and discrete conservative Q-learning (CQL) | Train on fixed trajectories, then evaluate in a new environment |
| Tank level | Stable-Baselines3 DDPG, TD3 and SAC versus zero action | Negative discounted squared deviation and effort cost, closer to zero is better |
| Three arms | UCB, Thompson sampling, contextual UCB | Cumulative expected regret against an oracle observing the context, lower is better |
| Two players | Independent epsilon-greedy learners in coordination and matching-pennies games | Mean training reward per player |

Courier state is twice the stop index plus the current lane. The correct lane earns one point and a switch costs 0.25. State 10 ends the route. Backward induction computes the Bellman optimum from the last stop to the first. Tests independently enumerate all 32 routes from both starting lanes. The fitted world model learns deterministic outcomes in a lookup table. Dyna-Q mixes observed steps and five simulated updates. The double estimator selects actions online and evaluates them with the target network. The dueling network centers its advantage estimates. CQL adds 0.2 times the log-sum-exp action value minus the logged action value, with both terms inside the penalty.

[Seed 42 transitions](../data/synthetic/phase_ix/courier_seed42.csv) contain 80 episodes. Four routes guarantee complete state-action coverage. The others choose a random action with probability 0.4 and otherwise use the optimal policy. This favorable dataset makes imitation relatively easy. BC and CQL receive only the records during fitting. Use tabular.generate(seed, episodes) to create a new log. Tank observations contain deviation and remaining time. Both tasks terminate at their intrinsic horizon.

## Interpretation and outputs

Default training seeds are 11, 23 and 42. Each frozen policy is evaluated on the same 32 environment seeds starting at 100000 with discount 0.95. Courier has only two possible initial states. The standard deviations in summary.csv and overview.png describe variation across training seeds. They are not confidence intervals. Training curves include exploration. The 400-step online runs, 400 offline gradient updates and 250 tabular episodes have different budgets. These are short demonstrations. The contextual bandit sees extra information. Multi-agent examples are repeated simultaneous games, without an equilibrium guarantee.

Each seed folder contains offline data, game histories, training curves, Q tables, PyTorch weights and Stable-Baselines3 archives. The runner reloads the latter and checks predictions. Weight files support inference, not exact continuation of training. Output files are replaced on rerun. runs.db appends measurements. The SQL example groups identical budgets and seeds. The optional --track flag records parameters and aggregate metrics in local MLflow tracking.db. Base R verifies default output and generates returns.png.

[Gymnasium horizons](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) · [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) · [Double Q-learning](https://arxiv.org/abs/1509.06461) · [Conservative Q-learning](https://arxiv.org/abs/2006.04779)
