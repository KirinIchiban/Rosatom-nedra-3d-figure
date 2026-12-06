class RecognitionNotConnected(NotImplementedError):
    pass

class StubRecognizer:
    def process(self, path, metadata, progress):
        raise RecognitionNotConnected('Алгоритмы распознавания ещё не подключены. Используйте демонстрационный проект или дождитесь интеграции модуля команды.')
