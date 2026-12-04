from application.dto.result import validate_result

def process_document(repository, recognizer, uid, progress=lambda n: None):
    data = repository.get(uid)
    result = validate_result(recognizer.process(repository.path(uid), data['metadata'], progress))
    repository.save_result(uid, result)
    return result
