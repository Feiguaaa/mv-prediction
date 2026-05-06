def get_config():
    return {
        'data_path': './data/mv_sequences',
        'seq_len': 6,
        'batch_size': 4,
        'epochs': 30,
        'lr': 1e-4,
        'device': 'cuda',
        'save_dir': './checkpoints',
    }
