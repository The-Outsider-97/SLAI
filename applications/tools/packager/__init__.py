"""Package one SLAI application for Windows and Android, with only the parts of SLAI it really uses.

    python -m applications.tools.packager <command> [--app FOLDER] [--phone]        (or: python ..\\tools\\package_app.py <command>, from the app)

    trace      run the application's features and write down which SLAI files they load   -> packaging/slai-files.txt (slai-files-android.txt)
    list       show what would be packaged
    build      freeze the application, those files and its Python packages into src-tauri/engine (Windows)
    smoke      use the finished package: the frozen engine, or with --phone the files the Android app carries
    android    add the Python service to the Android project Tauri generated

An application describes itself in ``packaging/app.json`` (see ``core.App``) and drives itself in ``packaging/exercise.py``:

    serve(work, root, phone) -> (port, token, close)     start the real service in this process (for ``trace``)
    exercise(port, token, work, phone) -> dict           use every feature that reaches into SLAI, through HTTP; raise if one fails

The result is self-contained: it needs no SLAI folder and no Python on the computer or phone.
"""
