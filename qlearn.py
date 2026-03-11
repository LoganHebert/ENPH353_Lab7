import random
import pickle
import csv


class QLearn:
    def __init__(self, actions, epsilon, alpha, gamma):
        self.q = {}
        self.epsilon = epsilon  # exploration constant
        self.alpha = alpha      # learning rate
        self.gamma = gamma      # discount factor
        self.actions = actions

    def loadQ(self, filename):
        '''
        Load the Q state-action values from a pickle file.
        '''
        with open(filename + ".pickle", "rb") as f:
            self.q = pickle.load(f)

        print("Loaded file: {}".format(filename + ".pickle"))

    def saveQ(self, filename):
        '''
        Save the Q state-action values in a pickle file.
        '''
        with open(filename + ".pickle", "wb") as f:
            pickle.dump(self.q, f)

        with open(filename + ".csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["state", "action", "q_value"])
            for (state, action), q_value in self.q.items():
                writer.writerow([state, action, q_value])

        print("Wrote to file: {}".format(filename + ".pickle"))

    def getQ(self, state, action):
        '''
        @brief returns the state, action Q value or 0.0 if the value is
            missing
        '''
        return self.q.get((state, action), 0.0)

    def chooseAction(self, state, return_q=False):
        '''
        @brief returns a random action epsilon % of the time or the action
            associated with the largest Q value in (1-epsilon)% of the time
        '''
        qs = [self.getQ(state, a) for a in self.actions]

        if random.random() < self.epsilon:
            action = random.choice(self.actions)
        else:
            maxQ = max(qs)
            best_actions = [i for i, q in enumerate(qs) if q == maxQ]
            i = random.choice(best_actions)
            action = self.actions[i]

        if return_q:
            return action, qs
        return action

    def learn(self, state1, action1, reward, state2):
        '''
        @brief updates the Q(state,value) dictionary using the bellman update
            equation
        '''
        old_q = self.getQ(state1, action1)
        max_q_new = max([self.getQ(state2, a) for a in self.actions])

        self.q[(state1, action1)] = old_q + self.alpha * (
            reward + self.gamma * max_q_new - old_q
        )
