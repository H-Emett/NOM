######################################
# Import                             #
######################################

import matplotlib.pyplot as plt
from firedrake.pyplot import triplot, tripcolor, streamplot
import numpy as np
from scipy.spatial import ConvexHull

from Library_utils import *
from typing import Union, Callable
from firedrake import Function, Mesh

######################################
# Visualize                          #
######################################



plt.rcParams.update({
    "pgf.texsystem": "pdflatex",  
    "text.usetex": False,
    "font.family": "serif",  
    "pgf.rcfonts": False,
})


def plot_f(f: Function, save: bool = False):
    fig, axes = plt.subplots()
    collection = tripcolor(f, axes=axes)
    collection.set_rasterized(True)
    fig.colorbar(collection)
    if save:
        plt.savefig(os_path.join(src_results,f.name()+".pgf"))
    plt.show()
    
def plot_list(f_list: list[Function], names_list: Union[None, list[str]] = None, save: bool = False):
    if names_list == None:
        names_list = [f.name() for f in f_list]
    n = len(f_list)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.atleast_1d(axes).flatten()

    for i, f in enumerate(f_list):
        ax = axes[i]
        collection = tripcolor(f, axes=ax)
        collection.set_rasterized(True)
        fig.colorbar(collection, ax=ax)
        ax.set_title(names_list[i])

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    if save:
        id_file = generate_hash_key("_".join(names_list), 10)
        plt.savefig(os_path.join(src_results, "List_f"+id_file+".pgf"))
    plt.show()

def plot_mesh(mesh: Mesh, save: bool = False):
    triplot(mesh)

    num_nodes = mesh.coordinates.dat.data_ro_with_halos.shape[0]
    num_cells = mesh.num_cells()
    tdim = mesh.topological_dimension()
    gdim = mesh.geometric_dimension()
    cell_type = mesh.ufl_cell().cellname()
    
    info_text = (
        f"Cell type: {cell_type}\n"
        f"Topological dim: {tdim}, Geometric dim: {gdim}\n"
        f"Nodes: {num_nodes}, Cells: {num_cells}"
    )
    
    ax = plt.gca()
    props = dict(boxstyle="round", facecolor="white", alpha=0.8)
    ax.text(0.01, 0.99, info_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', bbox=props)

    ax = plt.gca()
    
    coordinates = mesh.coordinates
    coords = coordinates.dat.data_ro_with_halos
    
    tdim = mesh.topological_dimension()
    topology = coordinates.function_space().finat_element.cell.get_topology()
    node_map = coordinates.exterior_facet_node_map().values_with_halo
    facets = mesh.exterior_facets
    local_facet_ids = facets.local_facet_dat.data_ro_with_halos
    
    for marker in mesh.exterior_facets.unique_markers:
        face_indices = facets.subset(int(marker)).indices
        for i in face_indices:
            local_facet_index = local_facet_ids[i]
            local_nodes = topology[tdim - 1][local_facet_index]
            global_nodes = node_map[i, local_nodes]
            pts = coords[global_nodes]
    
            center = np.mean(pts, axis=0)
    
            if coords.shape[1] == 2:
                ax.text(center[0], center[1], str(marker), color='red', fontsize=8, ha='center', va='center')
            elif coords.shape[1] == 3:
                ax.text(center[0], center[1], center[2], str(marker), color='red', fontsize=8, ha='center', va='center')
    if save:
        plt.savefig(os_path.join(src_results,"Mesh_"+mesh.name+".pgf"))
    plt.show()

    
def plot_eigenvalue_distribution_complex(A: np.ndarray ,title: str ="Distribution of Eigenvalues in the Complex Plane", plot_ellipse: bool = False, plot_circles: Union[list[int], bool] = [0.5, 0.1],  save: bool = False) -> list[float]:
    eigenvalues = np.linalg.eigvals(A)
    plt.figure(figsize= (6,6))

    theta = np.linspace(0, 2 * np.pi, 300)
    circle_x, circle_y = np.cos(theta), np.sin(theta)
    plt.plot(circle_x, circle_y, 'r--', linewidth=1.5, label=r'Unit circle ($|\lambda|$=1)')
        
    if plot_circles != False:
        r_green, r_black = plot_circles
        green_mask, black_mask = np.abs(eigenvalues - 1) <= r_green,  np.abs(eigenvalues) <= r_black
        blue_mask =  ~(green_mask | black_mask)
        green_eigvals, black_eigvals, blue_eigvals= eigenvalues[green_mask],  eigenvalues[black_mask], eigenvalues[blue_mask]
    
        plt.scatter(blue_eigvals.real, blue_eigvals.imag, color='blue', alpha=0.7, label=f'Blue (Other): {len(blue_eigvals)}')
        plt.scatter(green_eigvals.real, green_eigvals.imag, color='green', alpha=0.7, label=r'Green ($|\lambda - 1|$' + f'≤ {r_green}): {len(green_eigvals)}')
        plt.scatter(black_eigvals.real, black_eigvals.imag, color='black', alpha=0.7, label=r'Black ($|\lambda|$' + f'≤ {r_black}): {len(black_eigvals)}')
    
        
    
        green_circle_x, green_circle_y = 1 + r_green * circle_x, r_green * circle_y
        plt.plot(green_circle_x, green_circle_y, 'g--', linewidth=1.2, label=r'$|\lambda - 1|$ ≤ '+str(r_green))
    
        black_circle_x, black_circle_y = r_black * circle_x, r_black * circle_y
        plt.plot(black_circle_x, black_circle_y, 'k--', linewidth=1.2, label=r'$|\lambda|$ ≤ '+str(r_black))  
    else:
        plt.scatter(eigenvalues.real, eigenvalues.imag, color='blue', alpha=0.7, label=f'Blue : {len(eigenvalues)}')

    plt.axhline(0, color='black', linewidth=0.5)
    plt.axvline(0, color='black', linewidth=0.5)
    plt.xlabel("Real part")
    plt.ylabel("Imaginary part")
    plt.title(title)
    plt.grid(True)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.legend()

    print(f" |λ|_min: {min(np.abs(eigenvalues)):.4f} |λ|_max: {max(np.abs(eigenvalues)):.4f}")
    
    if plot_ellipse:
        c, focal_distance, a, b, angle  = min_enclosing_ellipse(eigenvalues)
        print("c: " , c, "f: ", focal_distance, "a: ", a,"b: ", b, "angle : ", angle)

        angle_rad = angle
        
        t = np.linspace(0, 2 * np.pi, 500)
        x = a * np.cos(t)
        y = b * np.sin(t)
        
        x_rot = x * np.cos(angle_rad) - y * np.sin(angle_rad)
        y_rot = x * np.sin(angle_rad) + y * np.cos(angle_rad)
        
        x_final = x_rot + c.real
        y_final = y_rot + c.imag
    
        plt.plot(x_final, y_final,'m--', label="Ellipse")

        def test_field_value(c, d, a):
            print("Constant conv: ", (a+ (a**2 - d**2)**(1/2))/(c+ (c**2 - d**2)**(1/2)))

        test_field_value(float(c.real), float(focal_distance/2) ,float(a))
        
    if save:
        try:
            plt.savefig(os_path.join(src_results,  title+'.pgf'))
            np.save(os_path.join(src_results,  title+'.npy'), eigenvalues)
        except:
            pass
    plt.show()

    return eigenvalues   


def min_enclosing_ellipse(points: list[complex], tol: float = 1e-5) -> list[float]:
    pts = np.array([[p.real, p.imag] for p in points])
    
    if len(pts) > 2:
        hull = ConvexHull(pts)
        pts = pts[hull.vertices]

    N, d_dim = pts.shape
    Q = np.column_stack((pts, np.ones(N)))
    err = tol + 1
    u = np.ones(N) / N
    
    while err > tol:
        X = Q.T @ np.diag(u) @ Q
        M = np.einsum('ij,jk,ki->i', Q, np.linalg.inv(X), Q.T)
        j = np.argmax(M)
        step_size = (M[j] - d_dim - 1) / ((d_dim + 1) * (M[j] - 1))
        new_u = (1 - step_size) * u
        new_u[j] += step_size
        err = np.linalg.norm(new_u - u)
        u = new_u
        
    center = u @ pts

    A = np.linalg.inv((pts - center).T @ np.diag(u) @ (pts - center) - np.eye(2) * 1e-10) / d_dim

    eigvals, eigvecs = np.linalg.eig(A)
    order = np.argsort(eigvals)
    axes = 1. / np.sqrt(eigvals[order])
    a, b = axes
    angle = np.arctan2(eigvecs[1, order[0]], eigvecs[0, order[0]])

    focal_distance = 2 * np.sqrt(abs(a**2 - b**2))
    c = complex(*center)

    return c, focal_distance, a, b, angle 

