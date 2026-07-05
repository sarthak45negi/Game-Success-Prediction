import sys


class CustomException(Exception):
    def __init__(self, message, error_detail):
        _, _, exc_tb = error_detail.exc_info()

        self.filename = exc_tb.tb_frame.f_code.co_filename
        self.lineno = exc_tb.tb_lineno
        self.message = message

        super().__init__(self.message)

    def __str__(self):
        return (
            f"Error occurred in Python file "
            f"[{self.filename}] "
            f"line number [{self.lineno}] "
            f"error message [{self.message}]"
        )