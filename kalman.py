import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

CORRIDOR_LENGTH = 50
TRUE_DOOR_POSITIONS = np.array([3, 8, 18, 26, 38, 45])

Q  = 0.5
R  = 1.5

def nearest_door_dist(pos, doors):
    if len(doors) == 0:
        return None
    diffs = doors - pos
    idx   = np.argmin(np.abs(diffs))
    return diffs[idx]

def h(pos, doors):
    return nearest_door_dist(pos, doors)

def dh_dx(pos, doors):
    if len(doors) == 0:
        return 0.0
    return -1.0 #h = door_j-x so dh/dx = -1

def kalman_step(mu, sigma, u, z, doors):
    mu_bar = mu + u
    sigma_bar = sigma + Q

    mu_bar = np.clip(mu_bar, 0, CORRIDOR_LENGTH - 1) 

    if z is not None and len(doors) > 0:
        H = dh_dx(mu_bar, doors) #jacobian
        z_hat = h(mu_bar, doors) #predicted
        S = H*sigma_bar*H + R #innovation covariance for kalman gain
        K = sigma_bar*H/S #kalman gain
        innov = z - z_hat #innovation itself
        mu_new = mu_bar + K*innov #shift by kalman gain times innvation
        sigma_new = (1 - K*H)*sigma_bar #shrinking uncertainty
    else:
        mu_new, sigma_new = mu_bar, sigma_bar

    mu_new = np.clip(mu_new, 0, CORRIDOR_LENGTH - 1)
    return mu_new, sigma_new

def simulate(true_start, filter_doors, n_steps=60):
    true_pos = true_start
    mu = CORRIDOR_LENGTH/2
    sigma = (CORRIDOR_LENGTH/2)**2
    true_hist, mu_hist, sigma_hist = [true_pos], [mu], [sigma]
    for _ in range(n_steps):
        true_pos = np.clip(true_pos+1+np.random.normal(0, 0.2), 0, CORRIDOR_LENGTH - 1)
        dist = nearest_door_dist(true_pos, TRUE_DOOR_POSITIONS)
        z = None
        if abs(dist) < 5:
            z = dist + np.random.normal(0, 1.0)
        mu, sigma = kalman_step(mu, sigma, 1.0, z, filter_doors)
        true_hist.append(true_pos)
        mu_hist.append(mu)
        sigma_hist.append(sigma)
    return np.array(true_hist), np.array(mu_hist), np.array(sigma_hist)

def plot_map():
    fig, ax = plt.subplots(figsize=(12, 2))
    ax.hlines(0, 0, CORRIDOR_LENGTH, colors='black', lw=4)
    for d in TRUE_DOOR_POSITIONS:
        ax.vlines(d, -0.5, 0.5, colors='blue', lw=3)
        ax.text(d, 0.7, str(d), ha='center', fontsize=9)
    ax.set_xlim(-1, CORRIDOR_LENGTH + 1)
    ax.set_ylim(-1, 1.5)
    ax.set_yticks([])
    ax.set_xlabel("Position")
    ax.set_title("Corridor map (blue ticks are doors)")
    fig.tight_layout()
    plt.show()

def plot_runs(title, filter_doors, starts, removed_doors=None):
    fig, axes = plt.subplots(len(starts), 1, figsize=(12, 4 * len(starts)))
    if len(starts) == 1:
        axes = [axes]
    for ax, start in zip(axes, starts):
        true_h, mu_h, sig_h = simulate(start, filter_doors)
        steps = np.arange(len(true_h))
        ax.plot(steps, true_h, 'k-',  label="True position")
        ax.plot(steps, mu_h,   'r--', label="KF estimate")
        ax.fill_between(steps, mu_h - 2*np.sqrt(sig_h), mu_h + 2*np.sqrt(sig_h),
                        alpha=0.2, color='red', label="2-sigma uncertainty")
        for d in filter_doors:
            ax.axhline(d, color='blue', ls='--', alpha=0.3, lw=1)
        if removed_doors is not None:
            for d in removed_doors:
                ax.axhline(d, color='gray', ls='--', alpha=0.3, lw=1)
        err = abs(true_h[-1] - mu_h[-1])
        ax.set_title(f"Start = {start}  |  Final error = {err:.1f} cells")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Position")
        ax.set_ylim(-2, CORRIDOR_LENGTH + 2)
        ax.legend(loc='upper left', fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    plt.show()

def plot_comparison(starts):
    removed = [3, 8]
    reduced = REDUCED_DOORS
    fig, axes = plt.subplots(len(starts), 2, figsize=(14, 4*len(starts)), sharey=True)
    fig.suptitle("Full map (left) vs Reduced map - doors 3 & 8 removed (right)", fontsize=12)
    for row, start in enumerate(starts):
        for col, (doors, label) in enumerate([(TRUE_DOOR_POSITIONS, "Full map"),
                                               (reduced, "Reduced map")]):
            ax = axes[row][col]
            true_h, mu_h, sig_h = simulate(start, doors)
            steps = np.arange(len(true_h))
            ax.plot(steps, true_h, 'k-', label="True position")
            ax.plot(steps, mu_h, 'r--', label="KF estimate")
            ax.fill_between(steps, mu_h - 2*np.sqrt(sig_h), mu_h + 2*np.sqrt(sig_h),
                            alpha=0.2, color='red')
            for d in doors:
                ax.axhline(d, color='blue', ls='--', alpha=0.3, lw=1)
            if col == 1:
                for d in removed:
                    ax.axhline(d, color='gray', ls='--', alpha=0.3, lw=1)
            err = abs(true_h[-1] - mu_h[-1])
            ax.set_title(f"{label} | Start={start} | Err={err:.1f}")
            ax.set_xlabel("Time step")
            if col == 0:
                ax.set_ylabel("Position")
            ax.set_ylim(-2, CORRIDOR_LENGTH + 2)
            ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    plt.show()

STARTS = [5, 25, 45]
REDUCED_DOORS = np.array([18, 26, 38, 45])

plot_map()
plot_runs("Full map, 3 starting positions", TRUE_DOOR_POSITIONS, STARTS)
plot_runs("Reduced map (doors 3 & 8 removed)", REDUCED_DOORS, STARTS, removed_doors=[3, 8])
plot_comparison(STARTS)