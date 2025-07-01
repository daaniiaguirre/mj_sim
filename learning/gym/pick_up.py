from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class SimpleBC:
    def __init__(self, observation_dim, action_dim, hidden_dim=64, lr=1e-3):
        """
        Simplified Behavior Cloning implementation

        Args:
            observation_dim: Dimension of observation space
            action_dim: Dimension of action space
            hidden_dim: Size of hidden layers
            lr: Learning rate
        """
        self.policy = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        # Memory buffers
        self.states = []
        self.actions = []

    def act(self, state):
        """Get action for given state"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state)
            action_tensor = self.policy(state_tensor)
            return action_tensor.numpy()

    def add_demonstration(self, state, action):
        """Add a single demonstration"""
        self.states.append(state)
        self.actions.append(action)

    def add_demonstrations(self, states, actions):
        """Add multiple demonstrations"""
        self.states.extend(states)
        self.actions.extend(actions)

    def train(self, epochs=10, batch_size=32):
        """Train on current demonstrations"""
        if len(self.states) == 0:
            print("No demonstrations to train on")
            return

        # Convert to numpy arrays
        states_np = np.array(self.states)
        actions_np = np.array(self.actions)

        # Convert to PyTorch tensors
        states = torch.FloatTensor(states_np)
        actions = torch.FloatTensor(actions_np)

        # Create dataset
        dataset = torch.utils.data.TensorDataset(states, actions)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )

        self.policy.train()

        for epoch in range(epochs):
            total_loss = 0
            for batch_states, batch_actions in dataloader:
                # Zero gradients
                self.optimizer.zero_grad()

                # Forward pass
                pred_actions = self.policy(batch_states)

                # Compute loss
                loss = self.loss_fn(pred_actions, batch_actions)

                # Backward pass
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            print(
                f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(dataloader):.4f}"
            )

    def save(self, path):
        """Save policy weights"""
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        """Load policy weights"""
        self.policy.load_state_dict(torch.load(path))
        self.policy.eval()


# Example usage:
if __name__ == "__main__":
    # Example dimensions
    OBS_DIM = 10
    ACT_DIM = 2

    # Create BC agent
    bc_agent = SimpleBC(OBS_DIM, ACT_DIM)

    # Generate some fake demonstrations
    demo_states = np.random.randn(100, OBS_DIM)  # 100 states
    demo_actions = np.random.randn(100, ACT_DIM)  # 100 corresponding actions

    # Add demonstrations and train
    bc_agent.add_demonstrations(demo_states, demo_actions)
    bc_agent.train(epochs=5)

    # Test the trained policy
    test_state = np.random.randn(OBS_DIM)
    action = bc_agent.act(test_state)
    print("Test action:", action)
