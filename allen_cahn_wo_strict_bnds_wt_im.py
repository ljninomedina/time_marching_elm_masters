import os
os.environ["DDE_BACKEND"] = "pytorch"
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import deepxde as dde
import warnings
from mpl_toolkits.mplot3d import Axes3D
from datetime import datetime
from scipy.io import loadmat

torch.manual_seed(42)
np.random.seed(42)
warnings.filterwarnings("ignore", category=UserWarning, module="torch.autograd.graph")

# GPU check, CUDA first, XPU second, otherwise CPU ----------------------------------------------
# Automatic device selection
if torch.cuda.is_available():
    device = torch.device("cuda:0")

elif hasattr(torch, "xpu") and torch.xpu.is_available():
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)

else:
    device = torch.device("cpu")

# Override DeepXDE's automatic device selection
torch.set_default_device(device)

print("PyTorch version:", torch.__version__)
print("DeepXDE version:", dde.__version__)
print("Default device:", torch.get_default_device())


def gen_testdata():
    data = loadmat("Allen_Cahn.mat")
    t = data["t"]
    x = data["x"]
    u = data["u"]
    xx, tt = np.meshgrid(x, t)
    X = np.vstack((np.ravel(xx), np.ravel(tt))).T
    y = u.flatten()[:, None]
    return X, y

# PDE and NN parameters ----------------------------------------------------------------------------
d = 0.001
Lx = 1.0
T = 1.0
dt = 0.01 # original 0.005. 0.01 matches DeepXDE
num_steps = int(T / dt)
#N_ic, N_col, and N_bc changed to current values to match DeepXDE
N_ic = 800 #original 500
N_col = 8000 #original value 2500, better value 5000
N_bc = 400 #original 200

# hidden_size_elm is sensitive, working range is 30-58 for 4 layers to achieve the 2 hill shape
hidden_size_pinn = 40 #30-50
hidden_size_elm = 30 #30-50
num_layers = 4 #4 gives two hill shape for elm
#PINN is very slow, so epochs_per_window should remain low. Decent visual results between 200-1000.
epochs_per_window = 500
lambda_bc = 500.0

nx = 200 #original 400, AllenCahn.mat is 200
x_ic = np.linspace(-Lx, Lx, N_ic)
u_ic = (x_ic**2 * np.cos(np.pi * x_ic)).reshape(-1, 1)

x_test_np = np.linspace(-Lx, Lx, nx).reshape(-1, 1)
test_x = torch.tensor(x_test_np, dtype=torch.float32).to(device)

# IC points
x_ic_tensor = torch.tensor(x_ic, dtype=torch.float32).unsqueeze(1).to(device)
u_ic_tensor = torch.tensor(u_ic, dtype=torch.float32).to(device)

# BC points
x_bc_left = -Lx * torch.ones(N_bc // 2, 1, device=device)
x_bc_right = Lx * torch.ones(N_bc // 2, 1, device=device)
x_bc_tensor = torch.cat((x_bc_left, x_bc_right), dim=0)
u_bc_target = -torch.ones(N_bc, 1, device=device)

# Final L2 Errors (correct t=1 slice only) ---------------------------------------------------------------------------------
x_data, u_true = gen_testdata()

# t=0
# Extract only the initial time slice (t=0) from reference data
mask_ic = np.abs(x_data[:,1] - 0.0) < 1e-8
u_true_ic = u_true[mask_ic].flatten()

#t=1
# Extract only the final time slice (t=1) from reference data
mask_final = np.abs(x_data[:,1] - 1.0) < 1e-8
x_final = x_data[mask_final, 0:1]
u_true_final = u_true[mask_final].flatten()

# NN setup -------------------------------------------------------------------------------------------
class SpatialPINN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Linear(1, hidden_size_pinn)]
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_size_pinn, hidden_size_pinn))
        layers.append(nn.Linear(hidden_size_pinn, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        y = x
        for layer in self.net[:-1]:
            y = torch.tanh(layer(y))
        return self.net[-1](y)

class SpatialELM(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(1, hidden_size_elm)])
        for _ in range(num_layers - 1):
            self.layers.append(nn.Linear(hidden_size_elm, hidden_size_elm))
        self.output = nn.Linear(hidden_size_elm, 1)
        self.activation = nn.Tanh()

        for layer in self.layers:
            nn.init.normal_(layer.weight, mean=0.0, std=np.sqrt(2 / hidden_size_elm))
            nn.init.normal_(layer.bias, mean=0.0, std=1.0)
            layer.weight.requires_grad = False
            layer.bias.requires_grad = False

    def hidden_forward(self, x):
        y = x
        for layer in self.layers:
            y = self.activation(layer(y))
        return y

    def forward(self, x):
        return self.output(self.hidden_forward(x))

# PINN Training -----------------------------------------------------------------------------------------------------------
print("\n=== Starting PINN training (Backward Euler time-marching) ===")
start_pinn = time.time()
model_pinn = SpatialPINN().to(device)

optimizer = torch.optim.LBFGS(
    model_pinn.parameters(),
    lr=0.1,
    max_iter=20,
    history_size=50,
    line_search_fn="strong_wolfe",
    tolerance_grad=1e-5,
    tolerance_change=1e-9
)

# IC fit
for _ in range(epochs_per_window):
    def ic_closure():
        optimizer.zero_grad()
        loss = torch.mean((model_pinn(x_ic_tensor) - u_ic_tensor)**2)
        loss.backward()
        return loss
    optimizer.step(ic_closure)

# print the residual so you can see progress
with torch.no_grad():
    ic_mse = torch.mean((model_pinn(x_ic_tensor) - u_ic_tensor)**2).item()
    print(f"PINN MSE error (t=0): {ic_mse:.4e}")
    print(f"PINN L2 relative error (t=0): {dde.metrics.l2_relative_error(u_ic_tensor.detach().cpu(), model_pinn(x_ic_tensor).detach().cpu()):.4e}")

u_pinn_history = [model_pinn(test_x).detach().cpu().numpy().flatten()]

for n in range(num_steps):
    if n % 20 == 0:
        print(f"PINN Step {n:3d}/{num_steps}  t = {n*dt:.4f}")
        x_col = np.random.uniform(-Lx, Lx, N_col)
        x_col_tensor = torch.tensor(x_col, dtype=torch.float32).unsqueeze(1).to(device)
    elif n == num_steps - 1:
        print(f"PINN Step {n+1:3d}/{num_steps}  t = {n*dt:.4f}")

    with torch.no_grad():
        u_old = model_pinn(x_col_tensor).detach()

    def closure():
        optimizer.zero_grad()
        x = x_col_tensor.clone().detach().requires_grad_(True)
        u_pred = model_pinn(x)
        u_x  = torch.autograd.grad(u_pred, x, torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x,   x, torch.ones_like(u_x),   create_graph=True)[0]
        f = d * u_xx + 5.0 * (u_pred - u_pred**3)
        residual = u_pred - u_old - dt * f
        loss_data = torch.mean(residual**2)
        u_bc = model_pinn(x_bc_tensor)
        loss_bc = torch.mean((u_bc + 1.0)**2)
        loss = loss_data + lambda_bc * loss_bc
        loss.backward()
        return loss

    for _ in range(epochs_per_window // 5):
        optimizer.step(closure)

    u_pinn_history.append(model_pinn(test_x).detach().cpu().numpy().flatten())

end_pinn = time.time()

u_pinn_final = model_pinn(torch.tensor(x_final, dtype=torch.float32).to(device)).detach().cpu().numpy().flatten()
print(f"PINN MSE error (final t=1): {dde.metrics.mean_squared_error(u_true_final, u_pinn_final):.4e}")
print(f"PINN L2 relative error (final t=1): {dde.metrics.l2_relative_error(u_true_final, u_pinn_final):.4e}")

# ELM Training (Picard-Backward-Euler + classic lstsq) ----------------------------------------------------
print("\n=== Starting ELM training (Picard Backward Euler + lstsq) ===")
torch.manual_seed(42)
np.random.seed(42)
start_elm = time.time()
model_elm = SpatialELM().to(device)

# IC fit (classic lstsq)
H = model_elm.hidden_forward(x_ic_tensor)
H_b = torch.cat((H, torch.ones(H.shape[0], 1, device=device)), dim=1)
beta = torch.linalg.lstsq(H_b, u_ic_tensor, rcond=1e-10).solution
model_elm.output.weight.data = beta[:hidden_size_elm].T
model_elm.output.bias.data = beta[-1]

# print the residual so you can see progress
with torch.no_grad():
    ic_mse = torch.mean((model_elm(x_ic_tensor) - u_ic_tensor)**2).item()
    print(f"ELM MSE error (t=0): {ic_mse:.4e}")
    print(f"ELM L2 relative error (t=0): {dde.metrics.l2_relative_error(u_ic_tensor.detach().cpu(), model_elm(x_ic_tensor).detach().cpu()):.4e}")

u_elm_history = [model_elm(test_x).detach().cpu().numpy().flatten()]

for n in range(num_steps):
    if n % 20 == 0:
        print(f"ELM Step {n:3d}/{num_steps}  t = {n*dt:.4f}")
        x_col = np.random.uniform(-Lx, Lx, N_col)
        x_col_tensor = torch.tensor(x_col, dtype=torch.float32).unsqueeze(1).to(device)
    elif n == num_steps - 1:
        print(f"ELM Step {n+1:3d}/{num_steps}  t = {n*dt:.4f}")

    # Picard linearization of Backward Euler ---------- -----------------------
    with torch.no_grad():
        u_old  = model_elm(x_col_tensor).detach()
        u_star = model_elm(x_col_tensor).detach() # provisional

    # Compute f(u_star) with a clean second-derivative graph
    x = x_col_tensor.clone().detach().requires_grad_(True)
    u = model_elm(x)
    # create_graph=True on first derivative, .sum() for cleanliness
    u_x  = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=False)[0]
    f_star = (d * u_xx + 5.0 * (u_star - u_star**3)).detach()

    # Linear target: u_new approx = u_old + dt * f_star
    target = u_old + dt * f_star

    # Classic lstsq
    H_col = model_elm.hidden_forward(x_col_tensor)
    H_b_col = torch.cat((H_col, torch.ones(N_col, 1, device=device)), dim=1)
    W_bc = np.sqrt(lambda_bc * N_col / N_bc)
    H_bc = model_elm.hidden_forward(x_bc_tensor)
    H_b_bc = torch.cat((H_bc, torch.ones(N_bc, 1, device=device)), dim=1)
    aug_H = torch.cat((H_b_col, H_b_bc * W_bc), dim=0)
    aug_T = torch.cat((target, u_bc_target * W_bc), dim=0)

    beta = torch.linalg.lstsq(aug_H, aug_T, rcond=1e-10).solution
    model_elm.output.weight.data = beta[:hidden_size_elm].T
    model_elm.output.bias.data = beta[-1]

    # ---------- Second Picard iteration (optional but recommended) ----------
    with torch.no_grad():
        u_star = model_elm(x_col_tensor).detach()

    x = x_col_tensor.clone().detach().requires_grad_(True)
    u = model_elm(x)
    u_x  = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=False)[0]
    f_star = (d * u_xx + 5.0 * (u_star - u_star**3)).detach()
    target = u_old + dt * f_star

    H_col = model_elm.hidden_forward(x_col_tensor)
    H_b_col = torch.cat((H_col, torch.ones(N_col, 1, device=device)), dim=1)
    W_bc = np.sqrt(lambda_bc * N_col / N_bc)
    H_bc = model_elm.hidden_forward(x_bc_tensor)
    H_b_bc = torch.cat((H_bc, torch.ones(N_bc, 1, device=device)), dim=1)
    aug_H = torch.cat((H_b_col, H_b_bc * W_bc), dim=0)
    aug_T = torch.cat((target, u_bc_target * W_bc), dim=0)

    beta = torch.linalg.lstsq(aug_H, aug_T, rcond=1e-10).solution
    model_elm.output.weight.data = beta[:hidden_size_elm].T
    model_elm.output.bias.data = beta[-1]

    u_elm_history.append(model_elm(test_x).detach().cpu().numpy().flatten())

end_elm = time.time()

u_elm_final  = model_elm(torch.tensor(x_final, dtype=torch.float32).to(device)).detach().cpu().numpy().flatten()
print(f"ELM MSE error (final t=1): {dde.metrics.mean_squared_error(u_true_final, u_elm_final):.4e}")
print(f"ELM L2 relative error (final t=1): {dde.metrics.l2_relative_error(u_true_final, u_elm_final):.4e}")

# DeepXDE (reference) ----------------------------------------------------------------------------------
print("\n=== Starting DeepXDE full space-time training ===")
torch.manual_seed(42)
np.random.seed(42)
start_deepxde = time.time()

def pde(x, y):
    dy_t = dde.grad.jacobian(y, x, i=0, j=1)
    dy_xx = dde.grad.hessian(y, x, i=0, j=0)
    return dy_t - d * dy_xx - 5 * (y - y**3)

def output_transform(x, y):
    return x[:, 0:1]**2 * torch.cos(np.pi * x[:, 0:1]) + x[:, 1:2] * (1 - x[:, 0:1]**2) * y

geom = dde.geometry.Interval(-1, 1)
timedomain = dde.geometry.TimeDomain(0, 1)
geomtime = dde.geometry.GeometryXTime(geom, timedomain)
data = dde.data.TimePDE(geomtime, pde, [], num_domain=8000, num_boundary=400, num_initial=800)
# Create network
net = dde.nn.FNN(
    [2] + [20] * 3 + [1],
    "tanh",
    "Glorot normal"
).to(device)

print("Network device:", next(net.parameters()).device)
net.apply_output_transform(output_transform)
model_deepxde = dde.Model(data, net)
model_deepxde.compile("adam", lr=1e-3)
model_deepxde.train(iterations=40000)
model_deepxde.compile("L-BFGS")
losshistory, train_state = model_deepxde.train()
end_deepxde = time.time()

# Build DeepXDE History On Same Grid ------------------------------------------------------------------
nt = len(u_pinn_history)
t_grid = np.linspace(0, T, nt)
X_mesh, T_mesh = np.meshgrid(x_test_np.flatten(), t_grid)
X_flat = np.hstack((X_mesh.flatten()[:, None], T_mesh.flatten()[:, None]))
u_deep_pred = model_deepxde.predict(X_flat).reshape(nt, nx)
u_deep_history = [u_deep_pred[i, :] for i in range(nt)]

# Evaluate models on the exact initial-time points
u_deep_ic = model_deepxde.predict(x_data[mask_ic]).flatten()
print(f"DeepXDE MSE error (t=0): {dde.metrics.mean_squared_error(u_true_ic, u_deep_ic):.4e}")
print(f"DeepXDE L2 relative error (t=0): {dde.metrics.l2_relative_error(u_true_ic, u_deep_ic):.4e}\n")

u_deep_final = model_deepxde.predict(x_data[mask_final]).flatten()
print(f"DeepXDE MSE error (t=1): {dde.metrics.mean_squared_error(u_true_final, u_deep_final):.4e}")
print(f"DeepXDE L2 relative error (t=1): {dde.metrics.l2_relative_error(u_true_final, u_deep_final):.4e}")

# Plots Setup -----------------------------------------------------------------------------------------------------------------------
now = datetime.now()
date_str = now.strftime("%Y-%m-%d")
time_str = now.strftime("%H-%M-%S")
device_str = device.type

def make_filename(part):
    return f"{part}_{device_str}_{date_str}_{time_str}.png"

# Final snapshots at t=1
u_pinn_t1 = model_pinn(test_x).detach().cpu().numpy().flatten()
u_elm_t1  = model_elm(test_x).detach().cpu().numpy().flatten()
x_at_t1 = np.hstack((x_test_np, np.ones_like(x_test_np))) # shape (nx, 2)
u_deep_t1 = model_deepxde.predict(x_at_t1).flatten()

# Snapshots at t=0 (first entry of the history lists)
u_pinn_t0 = u_pinn_history[0]
u_elm_t0  = u_elm_history[0]
u_deep_t0 = u_deep_history[0]
u_exact_t0 = (x_test_np**2 * np.cos(np.pi * x_test_np)).flatten()

# 2D plots -------------------------------------------------------------------
print("\nGenerating 2D plots")
plt.figure(figsize=(12, 5))

# Left: PINN & ELM & DeepXDE at t=0 + Exact IC
plt.subplot(1, 2, 1)
plt.plot(x_test_np, u_exact_t0, '--k', label='Exact IC', lw=2.5)
plt.plot(x_test_np, u_pinn_t0, label='PINN (t=0)', lw=2)
plt.plot(x_test_np, u_elm_t0,  label='ELM (t=0)', lw=2)
plt.plot(x_test_np, u_deep_t0, label='DeepXDE (t=0)', lw=2)
plt.title('Solution at t = 0.0')
plt.xlabel('x')
plt.ylabel('u(x, t=0)')
plt.grid(True)
plt.legend()

# Right: PINN & ELM & DeepXDE at t=1 only
plt.subplot(1, 2, 2)
plt.plot(x_test_np, u_pinn_t1, label='PINN (t=1)', lw=2)
plt.plot(x_test_np, u_elm_t1,  label='ELM (t=1)', lw=2)
plt.plot(x_test_np, u_deep_t1, label='DeepXDE (t=1)', lw=2)
plt.title('Solution at t = 1.0')
plt.xlabel('x')
plt.ylabel('u(x, t=1)')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig(make_filename("2D_t0_t1"))
plt.show()
print("\n2D plots saved")

# 3D Plots (3 side-by-side) ------------------------------------------------------------
print("\nGenerating 3D plots")
X, TT = np.meshgrid(x_test_np.flatten(), t_grid)
U_pinn = np.array(u_pinn_history)
U_elm  = np.array(u_elm_history)
U_deep = np.array(u_deep_history)

fig = plt.figure(figsize=(21, 7))

ax1 = fig.add_subplot(131, projection='3d')
ax1.plot_surface(X, TT, U_pinn, cmap='viridis', linewidth=0, antialiased=False)
ax1.set_xlabel('x')
ax1.set_ylabel('t')
ax1.set_zlabel('u(x, t)')
ax1.set_title('PINN')
ax1.view_init(elev=25, azim=-60)

ax2 = fig.add_subplot(132, projection='3d')
ax2.plot_surface(X, TT, U_elm, cmap='viridis', linewidth=0, antialiased=False)
ax2.set_xlabel('x')
ax2.set_ylabel('t')
ax2.set_zlabel('u(x, t)')
ax2.set_title('ELM (Picard-BE + lstsq)')
ax2.view_init(elev=25, azim=-60)

ax3 = fig.add_subplot(133, projection='3d')
ax3.plot_surface(X, TT, U_deep, cmap='viridis', linewidth=0, antialiased=False)
ax3.set_xlabel('x')
ax3.set_ylabel('t')
ax3.set_zlabel('u(x, t)')
ax3.set_title('DeepXDE')
ax3.view_init(elev=25, azim=-60)

plt.tight_layout()
plt.savefig(make_filename("3D_all_three"))
plt.show()
print("\n3D plots saved")

# Runtimes -----------------------------------------------------------------------------
print("\nRuntimes:")
print(f"PINN:     {end_pinn - start_pinn:.1f} s")
print(f"ELM:        {end_elm - start_elm:.1f} s")
print(f"DeepXDE:  {end_deepxde - start_deepxde:.1f} s")
