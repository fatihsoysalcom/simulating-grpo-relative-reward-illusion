import random

# Simulating Group Relative Policy Optimization (GRPO) reward normalization
# The article highlights how relative scoring can create an illusion of progress
# when absolute task difficulty or baseline generation quality changes.

class SimpleLLM:
    def __init__(self, capability):
        self.capability = capability  # Higher means better base completions

    def generate_outputs(self, prompt, num_samples=4):
        # Simulate generations with varying qualities based on model capability
        outputs = []
        for i in range(num_samples):
            # Base quality plus some random variance
            quality = self.capability + random.uniform(-0.2, 0.2)
            outputs.append(max(0.0, min(1.0, quality)))
        return outputs

def run_grpo_step(model, prompt):
    # 1. Sample a group of outputs for the same prompt
    rewards = model.generate_outputs(prompt)
    
    # 2. GRPO core mechanism: Calculate mean and std within the group
    mean_reward = sum(rewards) / len(rewards)
    variance = sum((r - mean_reward) ** 2 for r in rewards) / len(rewards)
    std_reward = max(variance ** 0.5, 1e-8)
    
    # 3. Normalize advantages relative to the group
    advantages = [(r - mean_reward) / std_reward for r in rewards]
    
    return rewards, advantages

def main():
    print("=== GRPO Post-Training Illusion Demonstration ===\n")
    
    # Scenario A: Stagnant base model generating mediocre outputs
    stagnant_model = SimpleLLM(capability=0.3)
    
    # Scenario B: Actually regressing absolute capability due to catastrophic forgetting
    regressed_model = SimpleLLM(capability=0.15)
    
    print("Evaluating Stagnant Model (Absolute quality ~0.3):")
    raw_stagnant, adv_stagnant = run_grpo_step(stagnant_model, "Solve X")
    print(f"  Raw Scores: {[round(r, 2) for r in raw_stagnant]}")
    print(f"  GRPO Advantages (Normalized): {[round(a, 2) for a in adv_stagnant]}")
    print(f"  Max Advantage awarded: {round(max(adv_stagnant), 2)} (Looks like great progress!)\n")
    
    print("Evaluating Regressed Model (Absolute quality dropped to ~0.15):")
    raw_regressed, adv_regressed = run_grpo_step(regressed_model, "Solve X")
    print(f"  Raw Scores: {[round(r, 2) for r in raw_regressed]}")
    print(f"  GRPO Advantages (Normalized): {[round(a, 2) for a in adv_regressed]}")
    print(f"  Max Advantage awarded: {round(max(adv_regressed), 2)} (STILL looks positive due to relative scaling!)\n")
    
    print("Conclusion: GRPO normalizes rewards within the group. Even if absolute"
          " performance drops, the best sample in a weak group still gets a positive advantage,"
          " creating a false illusion of optimization success on your metrics dashboard.")

if __name__ == "__mainmain__" if '__mainmain__' in locals() else __name__ == "__main__":
    main()
