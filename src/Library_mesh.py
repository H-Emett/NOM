######################################
# Import                             #
######################################
from firedrake import Mesh, CheckpointFile
from Library_utils import *

######################################
# Mesh                               #
######################################

def mesh_import(file_mesh: str) -> Mesh:
    name_mesh, type_ = file_mesh.split(".")
    mesh_path = os_path.join(src_mesh, file_mesh)
    if type_ == "msh":
        return Mesh(mesh_path, name = name_mesh)
    if type_ == "h5":
        with CheckpointFile(mesh_path, 'r') as afile:
            return afile.load_mesh(name_mesh)