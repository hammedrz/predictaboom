"""Where the packaged game starts."""
import multiprocessing

from outrun.play import main

if __name__ == "__main__":
    multiprocessing.freeze_support()  # the training process is this same program, started again
    main()
