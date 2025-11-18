######################################
# Import                             #
######################################

import hashlib
from os import path as os_path
import csv


from torch import Tensor, tensor

######################################
# Hash                               #
######################################

def generate_hash_key(long_string: str, max_length : int = 30) -> str :
    hash_object = hashlib.sha256()
    hash_object.update(long_string.encode('utf-8'))
    hash_key = hash_object.hexdigest()
    return str(hash_key[:max_length])

def tensor_to_hash(tensor: Tensor, n: int = 16) -> str:
    tensor_bytes = tensor.cpu().numpy().tobytes()
    hash_digest = hashlib.sha256(tensor_bytes).hexdigest()
    return str(hash_digest[:n])

######################################
# Path                               #
######################################

src_mesh = os_path.join(os_path.abspath(os_path.join(os_path.dirname(__file__), "..")), "Mesh")
src_data = "Data"
src_fields = os_path.join(os_path.abspath(os_path.join(os_path.dirname(__file__), "..")), "Fields")
src_results = "Results"

######################################
# Tools     csv                      #
######################################

def add_row_to_csv(file_name : str , title :str , value_list: list) -> None:
    with open(file_name, mode='a', newline='', encoding='utf-8') as csv_file:
        writer = csv.writer(csv_file)
        row = [title] + value_list
        writer.writerow(row)

def create_csv_file(file_name: str) -> None:
    with open(file_name, mode='w', newline='', encoding='utf-8') as f:
        pass