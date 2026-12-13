# 1D Finite Element Method implementation in Python
# Solving for solution: phi_exact = -1/2*x^2 + x
# By David Flores



import numpy as np
import matplotlib.pyplot as plt
from tkinter import font
import tkinter as tk
import cmath
import math

from pyparsing import line
import poisson_test as poisson

# Enable TeX
plt.rcParams['text.usetex'] = True

def local_to_global_linear_stiffness(elem_idx, elem_node_span, global_stiffness_matrix, h, alpha, beta, forcing_func):
    if elem_idx < 0 or elem_idx >= len(global_stiffness_matrix) - 1:
        raise ValueError("Element index out of bounds.") 
    
    # TODO: Define Basis Function (linear, poly, ...)  
    if elem_node_span == 2:
        # Linear Approximation Functions
        shape_function_1 = np.poly1d([0, (-1 / h), 1 / h])
        shape_function_2 = np.poly1d([0, (1 / h), 0])
    
    # TODO: Proper Indexing of shape function and material properties
    k11 = (alpha[elem_idx] / h) + (beta[elem_idx] * h / 3)
    k12 = (-alpha[elem_idx] / h) + (beta[elem_idx + 1] * h / 6)
    # shape_function_1.deriv()
    # k11 = (alpha * (shape_function_1**2)).polyint(0) + beta * (shape_function_1(1) ** 2) * forcing_func[elem_idx + 1]
    # k12 = (alpha * shape_function_1 * shape_function_2).deriv(0) + beta * (shape_function_1(1) * shape_function_2(1)) * forcing_func[elem_idx + 1]
    
    # Print shape function derivitive values for debugging
    # print(f"Element {elem_idx}: shape_function_1.deriv()(0)={shape_function_1.deriv()(0)}, shape_function_1.deriv()(1)={shape_function_1.deriv()(1)}")
    # print(f"Element {elem_idx}: shape_function_2.deriv()(0)={shape_function_2.deriv()(0)}, shape_function_2.deriv()(1)={shape_function_2.deriv()(1)}")
    
    # Compute local stiffness
    k_local = np.zeros((elem_node_span,elem_node_span), dtype=complex)
    # alpha_local = alpha[elem_idx:elem_idx + elem_node_span]
    # beta_local = beta[elem_idx:elem_idx + elem_node_span]
    for i in range(elem_node_span):
        # for j in range(2):
        #     # Integrate Kij
        #     kij = np.trapezoid(alpha[(elem_idx):(elem_idx + elem_node_span)] * shape_function_1.deriv()(i) * (shape_function_2.deriv()(j)), x = [0, 1], dx = .1)
        #     kij += np.trapezoid(beta[(elem_idx):(elem_idx + elem_node_span)] * shape_function_1(i) * (shape_function_2(j)), x = [0, 1], dx = .1)
        #     k_local[i, j] = kij
            # print(f"Element {elem_idx}: k_local[{i},{j}]={kij}, shape_function_1({i})={shape_function_1(i)}, shape_function_2({j})={shape_function_2(j)}")
            
        k_local[i, i] = k11
        # TODO: Add existential check for k12's idx 
        k_local[i, 1 - i] = k12
    
    
    # Assemble local stiffness into global stiffness matrix
    for i in range(elem_node_span):
        for j in range(elem_node_span):
            global_stiffness_matrix[elem_idx + i, elem_idx + j] += k_local[i, j]
            # print(f"global_stiffness_matrix[{elem_idx + i},{elem_idx + j}]={global_stiffness_matrix[elem_idx + i, elem_idx + j]}")

    # print(f"Element {elem_idx}: k_local assembled into global stiffness")

    
# Physical constants
epsilon_r = 5.0
mu_r = 1.0
mu0 = 4 * np.pi * 1e-7
eps0 = 8.854187817e-12

# Initialize problem parameters
n_elements = 4  # Number of elements
L = 1.0  # Length of the domain
h = L / n_elements  # Element length
n_nodes = n_elements + 1
n_exact_phi_resolution = 1000

# Boundary condition type (1 for Dirichlet, 2 for Neumann, 3 for 3rd Kind)
bc = 1
p = 0    # Starting value: phi(0) = p

# Neumann boundary parameters
# neumann_at = 1
q = 0    # Ending Flux: alpha * phi' + gamma * phi = q @ L
gamma = 0

# TODO: Change n_nodes to n_elem for alpha and beta arrays
alpha = np.zeros(n_nodes, dtype=complex)
beta = np.zeros(n_nodes, dtype=complex)


# Assemble Alpha, Beta, Forcing Function Coefficients
forcing_func = np.zeros(n_nodes, dtype=complex)
for i in range(n_nodes):
# x = i * h
    forcing_func[i] = 1.0
    alpha[i] = 1.0
    beta[i] = 0.0
    
    

def fem_1d(n_elements, h, n_nodes, bc, p, alpha, beta, forcing_func):
    global_stiffness_matrix = np.zeros((n_nodes, n_nodes), dtype=complex)
    b = np.zeros(n_nodes, dtype=complex)


    # Prepare the system of equations
    for i in range(n_elements):
        local_to_global_linear_stiffness(i, 2, global_stiffness_matrix, h, alpha, beta, forcing_func)
    
        # if (i % 10 == 0):  # Print every 10th element
        #     print(f"Element {i}: a[{i}]={global_stiffness_matrix[i, i]}, a[{i+1}]={global_stiffness_matrix[i+1, i+1]}, c[{i}]={global_stiffness_matrix[i, i+1]}")
        # print(f"Element {i}: a[{i}]={a[i]}, a[{i+1}]={a[i+1]}, c[{i}]={c[i]}")
    
        # TODO: Local to global b as well 
        b[i] += forcing_func[i] * (h / 2)
        b[i + 1] += forcing_func[i] * (h / 2)


    # Apply Boundry Conditions
    if bc == 1:
        # Derchlet boundary condition
        b[0] = p
        for i in range(1, n_nodes):
            b[i] -= global_stiffness_matrix[i ,0] * p
    
        global_stiffness_matrix[0, 0] = 1.0
        for i in range(1, n_nodes):
            global_stiffness_matrix[0, i] = 0.0
            global_stiffness_matrix[i, 0] = 0.0
    

    # elif bc == 2:
    #     # Apply Neumann boundary condition
    #     pass 
    # elif bc == 3:
    #     # Apply Robin (3rd Kind) boundary condition
        # global_stiffness_matrix[-1, -1] += gamma
        # b[-1] += q
        
    # # Check coefficient arrays
    # print(f"a: {a}")
    # print(f"b: {b}")
    # print(f"c: {c}")


    # for i in range(n_nodes):
    #     if i < n_nodes - 1: 
    #         print(f"K[{i}]: {a[i]:.2f}, c[{i}]: {c[i]:.2f}, b[{i}]: {b[i]:.2f}")


    # Solve the system of equations (using Gaussian elimination for tridiagonal matrix)
    # Find the modified coefficients for the tridiagonal system
    final_phi = np.zeros(n_nodes, dtype=complex)
    for i in range(1, n_nodes):
        global_stiffness_matrix[i,i] =  global_stiffness_matrix[i,i] - (global_stiffness_matrix[i-1,i]**2 / global_stiffness_matrix[i-1,i-1] )
        b[i] = b[i] - ((global_stiffness_matrix[i-1,i] * b[i-1]) /  global_stiffness_matrix[i-1,i-1])
        # print(f"coefficients; i={i}: global_stiffness={global_stiffness_matrix[i,i]}, b[i]={b[i]}")

    # Backwards Gaussian Elimination
    final_phi[-1] = b[-1] / global_stiffness_matrix[-1,-1]
    for i in range(n_nodes-2, 0, -1):
        final_phi[i] = (b[i] - global_stiffness_matrix[i,i+1] * final_phi[i+1]) / global_stiffness_matrix[i,i]

    # final_phi = np.linalg.solve(global_stiffness_matrix, b)
    return global_stiffness_matrix,b,final_phi,
    
    #FEM End


# Compute FEM solution
global_stiffness_matrix, b, final_phi = fem_1d(n_elements, h, n_nodes, bc, p, alpha, beta, forcing_func)

# Check coefficients and phi
for i in range(n_nodes):
    if i < n_nodes - 1: 
        print(f"K[{i},{i}]: {global_stiffness_matrix[i,i]:.2f}, K[{i},{i+1}]: {global_stiffness_matrix[i,i+1]:.2f}, b[{i}]: {b[i]:.2f}")
    print(f"Phi at node {i}: {final_phi[i]:.2f}")

# Model the exact solution for comparison and interpolate final_phi for graphing
exact_phi = np.zeros(n_exact_phi_resolution, dtype=complex)
for i in range(n_exact_phi_resolution):
    x = i * h / (n_exact_phi_resolution / n_elements)
    exact_phi[i] = x + (-1/2) * x**2

resized_final_phi = np.interp(
    np.linspace(0, len(final_phi) - 1, n_exact_phi_resolution),
    np.arange(len(final_phi)),
    final_phi,
)

# Calc Residual, Avg Error, and Error till element
# error_till_e = np.zeros(n_exact_phi_resolution, dtype=float)
residual = np.zeros(n_exact_phi_resolution, dtype=float)
if exact_phi[0] != 0: residual[0] = np.abs(exact_phi[0] - resized_final_phi[0]) / np.abs(exact_phi[0])
residual[1:] = np.abs(exact_phi[1:] - resized_final_phi[1:]) / np.abs(exact_phi[1:])
residual = np.nan_to_num(residual)
error = np.sum(residual) / n_nodes
print(f"Average Error: {error:.6f}")



### Plotting
# FEM Solution vs Exact Solution
# Add equation near plotted line
# Add equation near plotted line
x = np.linspace(0, L, n_exact_phi_resolution) 
fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
plt.plot(x, np.abs(resized_final_phi), 'b-', linewidth=1.5)
plt.plot(x, np.abs(exact_phi), 'r--', linewidth=1.5)
ax.set_yticks([0, 0.25, 0.5])
ax.set_yticklabels([r"0", r".25", r".5"], color="k", size=16)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xticklabels([r"0", r".25", r".5", r".75", r"1"], color="k", size=16)
plt.legend(['FEM Solution', 'Exact Solution'], shadow = True, handlelength=2, fontsize=18)
plt.text(0.65, 0.4, r'$\phi_{exact}(x) = x - \frac{1}{2}x^2$', fontsize=48, color='C3')
plt.xlabel(r'\textbf{x (m)}', fontsize=20, labelpad=10)
# plt.ylabel(r'\textbf{}', fontsize=20, rotation = 90)
plt.title(r'\textbf{1D FEM vs Exact Solution}', fontsize = 28)
plt.grid(True)
plt.show()

# # Domain vs Residual
# domain_space = np.linspace(0, L, n_exact_phi_resolution)
# plt.figure(figsize=(10, 5))
# plt.plot(domain_space, residual, 'r-', linewidth=1.5)
# plt.xlabel(r'\textbf{x}', fontsize=20, labelpad=10)
# # ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
# # ax.set_xticklabels([r"\bf{0}", r"\bf{.25}", r"\bf{.5}", r"\bf{.75}", r"\bf{1}"], color="k", size=20)
# plt.ylabel(r'\textbf{Residual}', fontsize=20, rotation=90, labelpad=10)
# plt.yscale('log')
# # ax.set_yticks([10**-3, 10*-2, 10*-1, 10**0])
# # ax.set_yticklabels([r"\bf{10^-3}", r"\bf{10^-2}",0,  r"\bf{10^-1}", r"\bf{10^0}"], color="k", size=20)
# plt.title(r'\textbf{Relative Residual Error}', fontsize=28)
# plt.grid(True)
# plt.show()
# TODO: Increase size of tick labels (tick params doesn't work; xticklabels doesn't work)
# TODO: Store residuals of first 3 iterations and plot together
# TODO: Overlay FEM solutions for different element counts
# TODO: Define residual as relative to ...

# h_decreasing_space = np.linspace(h, h*element_space, elemErr_plot_h_iter)
# plt.figure(figsize=(10, 5))
# plt.plot(h_decreasing_space, error, 'm-', linewidth=1.5)
# plt.yscale('log')
# # plt.gca().invert_xaxis()
# plt.xlabel('Domain Length (decreasing)')
# plt.ylabel('Error')
# plt.title('Domain Length (decreasing) vs Residual Error')
# plt.grid(True)
# plt.show()

# exit(0)

# TODO: Error vs h decreasing in log scale
elemErr_plot_h_res = 10
elemErr_plot_h_iter = 50
error = np.zeros(elemErr_plot_h_iter, dtype=float)
residual_plot = []
n_exact_phi_resolution *= elemErr_plot_h_res
exact_phi = np.zeros(n_exact_phi_resolution, dtype=complex)
residual_plot_index = 0
for i in range(n_exact_phi_resolution):
    x = i * h / (n_exact_phi_resolution / n_elements)
    exact_phi[i] = x + (-1/2) * x**2
for i in range(1, elemErr_plot_h_iter + 1):
    if (i//1000) == 0:print(f"Running FEM for {i * elemErr_plot_h_res} elements...")
    n_elements = i * elemErr_plot_h_res
    h = L / (n_elements)
    n_nodes = n_elements + 1
    
    alpha = np.ones(n_nodes, dtype=complex)
    beta = np.zeros(n_nodes, dtype=complex)
    forcing_func = np.ones(n_nodes, dtype=complex)
    final_phi = np.zeros(n_nodes, dtype=complex)
    
    global_stiffness_matrix, b, final_phi = fem_1d(n_elements, h, n_nodes, bc, p, alpha, beta, forcing_func)
        
    
    if i == 1:
        print(f"final phi: {final_phi}")
    
    # Resize Phi for Residual and Error Calc
    resized_final_phi = np.interp(
        np.linspace(0, len(final_phi) - 1, n_exact_phi_resolution),
        np.arange(len(final_phi)),
        final_phi,
    )    

    # Calc Residual, Avg Error, and Error till element
    residual = np.zeros(n_exact_phi_resolution, dtype=float)
    if exact_phi[0] != 0: residual[0] = np.abs(exact_phi[0] - resized_final_phi[0]) / np.abs(exact_phi[0])
    residual[1:] = np.abs(exact_phi[1:] - resized_final_phi[1:]) / np.abs(exact_phi[1:])
    residual = np.nan_to_num(residual)
    error[i-1] = np.sum(residual) / n_nodes
    if (i % 5 == 0):
        print(f"Average Error[{i-1}]: {error[i-1]:.12f}")
        
    if i == 1 or i == 10 or i == 25:
        residual_plot.append(residual)
        residual_plot_index += 1
        
    # error_till_e = np.zeros(n_nodes, dtype=float)
    # print(f"Sum of residuals: {residual}")
    # for k in range(n_nodes):
        # error_till_e[i] = np.sum(residual) / n_nodes
    # if k ==  10 or k == 100 or k == 1000 or k == n_nodes - 1:
    #     print(f"Residual at element {k}: {residual[k]:.6f}")
    #     print(f"Error till element {k}: {error_till_e[k]:.6f}")
    # print(f"Average Error[{i-1}]: {error[i-1]:.6f}")
    
    # print(f"Average Error[{i-1}]: {error[i-1]:.12f}")
        
        # for k in range(n_nodes):
        #     print(f"Node {k}: {final_phi[k]:.6f}")
        #     print(f"Exact Phi at node {k}: {exact_phi[k]:.6f}")
        #     print(f"Residual at element {k}: {residual[k]:.6f}")
            # print(f"Error till element {k}: {error_till_e[k]:.6f}")
            

# Error vs Element
# domain_space = np.linspace(elemErr_plot_h_res, elemErr_plot_h_iter * elemErr_plot_h_res, elemErr_plot_h_iter)
# plt.figure(figsize=(10, 5))
# plt.plot(domain_space, error, 'r-', linewidth=1.5)
# plt.xlabel(r'\textbf{Number of Elements}', fontsize=20)
# ax.set_xlim([elemErr_plot_h_res, elemErr_plot_h_iter * elemErr_plot_h_res])
# # ax.set_xticks([10*elemErr_plot_h_res, 20*elemErr_plot_h_res, 30*elemErr_plot_h_res, 40*elemErr_plot_h_res, 50*elemErr_plot_h_res])
# # ax.set_xticklabels([ r"\bf{100}", r"\bf{200}", r"\bf{300}", r"\bf{400}", r"\bf{500}"], color="k", size=20)
# plt.yscale('log')
# plt.ylabel(r'\textbf{Error}', fontsize=20, rotation=90, labelpad=10)
# # ax.set_yticks([10**-3, 10*-2, 10*-1, 10**0])
# # ax.set_yticklabels([r"\bf{10^-3}", r"\bf{10^-2}", r"\bf{10^-1}", r"\bf{10^0}"], color="k", size=20)
# plt.title(r'\textbf{Number of Elements vs Residual Error}', fontsize=28)
# plt.grid(True)
# plt.show()

# Domain vs Residual
residual_plot = np.asarray(residual_plot)
domain_space = np.linspace(0, L, n_exact_phi_resolution)
plt.figure(figsize=(10, 5))
plt.plot(domain_space, residual_plot[0], 'r-', linewidth=1.5, )
plt.plot(domain_space, residual_plot[1], 'g-', linewidth=1.5, )
plt.plot(domain_space, residual_plot[2], 'b-', linewidth=1.5, )
plt.xlabel(r'\textbf{Domain Space}', fontsize=20, labelpad=10)
plt.legend(['10 elements', '100 elements', '2500 elements'], shadow = True, handlelength=2, fontsize=18)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], labels=[r"\bf{0}", r"\bf{.25}", r"\bf{.5}", r"\bf{.75}", r"\bf{1}"], fontsize = 18)
plt.ylabel(r'\textbf{Relative Residual Error}', fontsize=20, rotation=90, labelpad=10)
plt.yscale('log')
ax.set_yticks([10**-3, 10**-2, 10**-1, 10**0], labels=[r"\bf{10^-3}", r"\bf{10^-2}", r"\bf{10^-1}", r"\bf{10^0}"], fontsize = 18)
plt.title(r'\textbf{Residual Error relative to the Exact Solution}', fontsize=28)
plt.grid(True)
plt.show()
# TODO: Increase size of tick labels (tick params doesn't work; xticklabels doesn't work)
# TODO: Store residuals of first 3 iterations and plot together
# TODO: Overlay FEM solutions for different element counts
# TODO: Define residual as relative to ...

# Mesh Resolution vs Relative Error
h_decreasing_space = np.linspace(L/elemErr_plot_h_res, L/(elemErr_plot_h_iter * elemErr_plot_h_res), elemErr_plot_h_iter)
plt.figure(figsize=(10, 5))
plt.plot(h_decreasing_space, error, 'm-', linewidth=1.5)
plt.yscale('log')
plt.gca().invert_xaxis()
plt.xlabel(r'\textbf{Mesh Resolution}', fontsize=20)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.ylabel(r'\textbf{Relative Residual Error}', fontsize=20, rotation=90, labelpad=10)
plt.title(r'\textbf{Relative Residual Error across Mesh Resolutions}', fontsize=28)
plt.grid(True)
plt.show()
