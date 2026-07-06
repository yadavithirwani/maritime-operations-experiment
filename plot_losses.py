import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_marl_losses():
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # 1. Evader Losses
    evader_csv = "marl_logs/evader/progress.csv"
    if os.path.exists(evader_csv):
        df_e = pd.read_csv(evader_csv)
        if 'train/loss' in df_e.columns and 'train/value_loss' in df_e.columns:
            axes[0].plot(df_e['time/total_timesteps'], df_e['train/loss'], label="Policy Loss")
            axes[0].plot(df_e['time/total_timesteps'], df_e['train/value_loss'], label="Value Loss")
            axes[0].set_title("Evader Training Losses")
            axes[0].set_xlabel("Timesteps")
            axes[0].set_ylabel("Loss")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
    else:
        axes[0].set_title("Evader Logs Not Found")

    # 2. Interceptor Losses
    interceptor_csv = "marl_logs/interceptor/progress.csv"
    if os.path.exists(interceptor_csv):
        df_i = pd.read_csv(interceptor_csv)
        if 'train/loss' in df_i.columns and 'train/value_loss' in df_i.columns:
            axes[1].plot(df_i['time/total_timesteps'], df_i['train/loss'], label="Policy Loss", color="orange")
            axes[1].plot(df_i['time/total_timesteps'], df_i['train/value_loss'], label="Value Loss", color="red")
            axes[1].set_title("Interceptor Training Losses")
            axes[1].set_xlabel("Timesteps")
            axes[1].set_ylabel("Loss")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
    else:
        axes[1].set_title("Interceptor Logs Not Found")

    plt.tight_layout()
    plt.savefig("marl_training_losses.png", dpi=150)
    print("Saved plot to marl_training_losses.png")
    
if __name__ == "__main__":
    plot_marl_losses()
