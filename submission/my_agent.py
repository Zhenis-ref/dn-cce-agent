from .dn_controller import DNCCEAgent


def make_agent(env, this_directory_path=None):
    return DNCCEAgent(env)
