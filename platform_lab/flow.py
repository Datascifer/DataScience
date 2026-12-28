from metaflow import FlowSpec, step


class Training(FlowSpec):
    @step
    def start(self):
        from platform_lab.pipeline import run

        self.metrics = run()
        self.next(self.end)

    @step
    def end(self):
        print(self.metrics)


if __name__ == "__main__":
    Training()
