"""判斷本次受控載入是否建立標記。"""


def marker_created(path, load):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    load()
    return path.is_file()
