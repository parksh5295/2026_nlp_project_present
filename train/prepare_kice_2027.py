"""Backward-compatible entry → prepare_kice_csat.py """
from prepare_kice_csat import process_year

if __name__ == "__main__":
    process_year("2027", do_images=True)
