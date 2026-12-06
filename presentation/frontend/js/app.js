
'use strict';

function cleanLithology(value) {
    if (value == null) return value;
    return String(value)
        .replace(/^(?:(?:Требует проверки|Требуется проверка)\s*:\s*)+/i, '')
        .replace(/\s*\(вариант\s+[^)]*\)/gi, '')
        .trim() || 'Не определено';
}


const $ = id => document.getElementById(id);

const state = {
    data: null,
    tab: 'section',
    zoom: 1,
    profile: null,
    selected: null,
    busy: false,
    epoch: 0
};

let tableFilter = '';
let showBoxes = true;
let modelRequest = 0;
let ready = false;


// ==================================================
// ПОДКЛЮЧЕНИЕ К PYTHON
// ==================================================

function api() {
    if (!window.pywebview?.api) {
        throw new Error(
            'Python API не подключён. Запустите приложение через main.py.'
        );
    }

    return window.pywebview.api;
}


// ==================================================
// ФОРМАТИРОВАНИЕ ЧИСЕЛ
// ==================================================

const fmt = v => v == null
    ? '—'
    : Number(v).toLocaleString('ru-RU', {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2
    });


// ==================================================
// ЖУРНАЛ СОБЫТИЙ
// ==================================================

function log(message, error = false) {
    const text = String(message);

    const entry = document.createElement('div');

    entry.textContent =
        new Date().toLocaleTimeString('ru-RU') +
        ' · ' +
        text;

    if (error) {
        entry.style.color = '#e49b91';
    }

    $('log').prepend(entry);

    $('message').textContent = text;

    $('message').dataset.error = String(error);

    if (error) {
        $('journalpanel').hidden = false;

        $('journal').setAttribute(
            'aria-expanded',
            'true'
        );

        console.error(text);
    }
}


// ==================================================
// УПРАВЛЕНИЕ ДОСТУПНОСТЬЮ КНОПОК
// ==================================================

function controls() {
    // GEOSECTION_DELETE_CONTROLS
    document.querySelectorAll('.document-remove').forEach(button => {
        button.disabled = state.busy;
    });

    const active = !!state.data;

    $('import').disabled = state.busy;

    $('process').disabled =
        !active ||
        state.busy ||
        !!state.data?.document.demo;

    $('export').disabled =
        !state.data?.result ||
        state.busy;

    $('save').disabled =
        !active ||
        state.busy;
}


// ==================================================
// БЕЗОПАСНОЕ ВЫПОЛНЕНИЕ ОПЕРАЦИЙ
// ==================================================

async function run(fn) {
    if (state.busy) return;

    state.busy = true;

    try {
        controls();

        await fn();

    } catch (e) {

        log(
            'Ошибка: ' + (e.message || String(e)),
            true
        );

    } finally {

        state.busy = false;

        controls();
    }
}


// ==================================================
// СПИСОК ЗАГРУЖЕННЫХ ДОКУМЕНТОВ
// ==================================================

// GEOSECTION_DELETE_FIX
function confirmDelete(name) {
    const dialog = document.createElement('dialog');
    const title = document.createElement('h3');
    title.textContent = 'Удалить документ?';
    const message = document.createElement('p');
    message.textContent = name + ': локальная копия и результаты будут удалены. Исходный файл вне GeoSection не изменится.';
    const cancel = document.createElement('button');
    cancel.textContent = 'Отмена';
    const yes = document.createElement('button');
    yes.textContent = 'Удалить';
    yes.style.marginLeft = '8px';
    dialog.append(title, message, cancel, yes);
    document.body.append(dialog);
    return new Promise(resolve => {
        dialog.addEventListener('close', () => {
            const accepted = dialog.returnValue === 'delete';
            dialog.remove();
            resolve(accepted);
        }, {once: true});
        cancel.onclick = () => dialog.close('cancel');
        yes.onclick = () => dialog.close('delete');
        dialog.showModal();
        cancel.focus();
    });
}

async function deleteDocument(doc) {
    if (state.busy || !await confirmDelete(doc.name) || state.busy) return;
    await run(async () => {
        const result = await api().delete_document(doc.id);
        if (!result?.ok) throw new Error(result?.message || 'Не удалось удалить документ');
        if (typeof processingTimes !== 'undefined') processingTimes.delete(doc.id);
        if (state.data?.document.id === doc.id) {
            ++state.epoch;
            if (typeof modelRequest !== 'undefined') ++modelRequest;
            state.data = null;
            state.profile = null;
            state.selected = null;
            state.zoom = 1;
            if (typeof tableFilter !== 'undefined') tableFilter = '';
            $('source').removeAttribute('src');
            $('imagewrap').hidden = true;
            $('empty').hidden = false;
            $('title').textContent = 'Геологические разрезы';
            $('subtitle').textContent = 'Загрузите изображение, затем запустите распознавание.';
            $('mode').textContent = 'НЕТ ДОКУМЕНТА';
            $('dimensions').textContent = '';
            $('zoom').textContent = '100%';
            $('overlay').replaceChildren();
            if ($('trace')) $('trace').textContent = '';
            if ($('traceflag')) $('traceflag').textContent = 'Нет выбранной точки';
            if ($('tracedetails')) $('tracedetails').open = false;
            $('metadata').reset();
            if (window.Plotly) window.Plotly.purge($('plot'));
            $('plot').replaceChildren();
            $('coordnote').textContent = 'Нет данных для 3D.';
            metrics();
            fillProfiles();
            renderTable();
            tab('section');
            const remaining = (await api().list_documents()).filter(d => !d.demo);
            if (remaining.length) {
                if (typeof openDocument === 'function') await openDocument(remaining[0].id);
                else await open(remaining[0].id);
            }
        }
        await refresh();
        log('Удалён документ: ' + doc.name + (result.warning ? '. ' + result.warning : ''), !!result.warning);
    });
}

async function refresh() {
    const docs = (await api().list_documents()).filter(d => !d.demo);
    $('doccount').textContent = docs.length;
    const root = $('docs');
    root.replaceChildren();
    if (!docs.length) {
        const empty = document.createElement('p');
        empty.className = 'hint';
        empty.textContent = 'Пока здесь пусто';
        root.append(empty);
    }
    for (const d of docs) {
        const row = document.createElement('div');
        row.className = 'document-row';
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'doc' + (d.id === state.data?.document.id ? ' selected' : '');
        b.textContent = d.name;
        const info = document.createElement('small');
        info.textContent = `${d.width} × ${d.height} px · ${d.has_result ? 'результат' : 'оригинал'}`;
        b.append(info);
        b.onclick = () => run(() => typeof openDocument === 'function' ? openDocument(d.id) : open(d.id));
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'document-remove';
        remove.textContent = '×';
        remove.disabled = state.busy;
        remove.title = 'Удалить ' + d.name;
        remove.setAttribute('aria-label', remove.title);
        remove.onclick = () => deleteDocument(d).catch(e => log(e.message || String(e), true));
        row.append(b, remove);
        root.append(row);
    }
}


// ==================================================
// ОТКРЫТИЕ ДОКУМЕНТА
// ==================================================

async function openDocument(id) {

    const token = ++state.epoch;

    ++modelRequest;

    const data = await api().get_document(id);

    if (!data?.document) {

        throw new Error(
            'Не удалось получить данные документа'
        );
    }

    const src = await api().get_image(id);

    if (token !== state.epoch) return;

    state.data = data;

    tableFilter = '';

    state.profile =
        data.result?.profiles?.[0]?.id || null;

    state.selected = null;

    state.zoom = 1;

    $('source').src = src;

    $('imagewrap').hidden = false;

    $('empty').hidden = true;

    $('title').textContent =
        data.metadata?.title?.trim() ||
        data.document.name;

    $('subtitle').textContent =
        data.result
            ? 'Объединённые данные всех разрезов листа'
            : 'Исходный лист · ожидает распознавания';

    $('mode').textContent =
        data.result
            ? 'РЕЗУЛЬТАТ'
            : 'ЗАГРУЖЕНО';

    $('dimensions').textContent =
        `${data.document.width} × ${data.document.height} px`;

    for (const el of $('metadata').elements) {

        if (el.name) {

            el.value =
                data.metadata?.[el.name] ?? '';
        }
    }

    $('trace').textContent =
        'Выберите слой в таблице или в 3D-сцене.';

    $('traceflag').textContent =
        'Нет выбранной точки';

    $('overlay').replaceChildren();

    $('overlay').setAttribute(
        'viewBox',
        `0 0 ${data.document.width} ${data.document.height}`
    );

    drawProfileBoxes();

    $('tracedetails').open = false;

    metrics();

    fillProfiles();

    renderTable();

    await refresh();

    tab(
        data.result
            ? 'table'
            : 'section'
    );

    controls();
}


// ==================================================
// ПОЛУЧЕНИЕ ПРОФИЛЕЙ
// ==================================================

function profiles() {

    return state.data?.result?.profiles || [];
}


function current() {

    return profiles().find(

        p => String(p.id) === String(state.profile)
    );
}


// ==================================================
// СЧЁТЧИКИ ПРОФИЛЕЙ, СКВАЖИН И СЛОЁВ
// ==================================================

function metrics() {
    const p = profiles();

    const wells = p.flatMap(
        item => item.boreholes || []
    );

    $('np').textContent =
        state.data?.result
            ? p.length
            : '—';

    $('nw').textContent =
        state.data?.result
            ? wells.length
            : '—';

    $('nl').textContent =
        state.data?.result
            ? Math.max(
                0,
                ...wells.map(
                    well => (well.layers || []).length
                )
            )
            : '—';

    $('status').textContent =
        state.data?.result
            ? 'Готово'
            : state.data
                ? 'Загружено'
                : 'Ожидание';
}


// ==================================================
// ФИЛЬТРАЦИЯ ПО РАЗРЕЗАМ
// ==================================================

function fillProfiles() {

    const list = profiles();

    const table = $('profile');

    const model = $('profile3');

    table.replaceChildren(

        new Option('Все разрезы', '')
    );

    model.replaceChildren();

    for (const p of list) {

        table.append(

            new Option(
                p.name || p.id,
                p.id
            )
        );

        model.append(

            new Option(
                p.name || p.id,
                p.id
            )
        );
    }

    table.value = tableFilter;

    model.value = state.profile || '';

    table.onchange = () => {

        tableFilter = table.value;

        renderTable();
    };

    model.onchange = () => {

        state.profile = model.value;

        if (state.tab === 'three') {

            render3d();
        }
    };
}


// ==================================================
// ЕДИНАЯ ТАБЛИЦА СКВАЖИН
// ==================================================

function renderTable() {

    const all = profiles().flatMap(

        p => (p.boreholes || []).map(

            w => ({ p, w })
        )
    );

    const visible = all.filter(

        ({ p }) =>
            !tableFilter ||
            String(p.id) === String(tableFilter)
    );

    // Максимальное количество слоёв.

    const count = Math.max(

        0,

        ...all.map(

            ({ w }) =>
                (w.layers || []).length
        )
    );

    // Количество интервалов оруднения >= 0.01%.

    const hi = Math.max(

        0,

        ...all.map(

            ({ w }) =>
                (w.ore_high || []).length
        )
    );

    // Количество интервалов оруднения < 0.01%.

    const lo = Math.max(

        0,

        ...all.map(

            ({ w }) =>
                (w.ore_low || []).length
        )
    );

    // Совместимость со старыми сохранёнными данными.

    const legacy = all.some(

        ({ w }) =>
            w.ore_template?.some(
                v => v != null
            )
    );

    const columns = [

        '№ скв.',

        'Устье, м',

        'Уровень воды, м'
    ];

    // Добавляем столбцы слоёв.

    for (let i = 1; i <= count; i++) {

        columns.push(

            `Подошва ${i}, м`,

            `Литология ${i}`
        );
    }

    // Добавляем столбцы оруднений.

    for (const [n, label] of [

        [hi, '≥0,01%'],

        [lo, '<0,01%']

    ]) {

        for (let i = 1; i <= n; i++) {

            columns.push(

                `Оруднение ${label} ${i}: от, м`,

                'до, м'
            );
        }
    }

    if (legacy) {

        columns.push(

            'AN (шаблон)',

            'AO (шаблон)'
        );
    }

    // Формирование заголовков.

    const header = $('columns');

    header.replaceChildren();

    for (const title of columns) {

        const th = document.createElement('th');

        th.textContent = title;

        header.append(th);
    }

    // Формирование строк таблицы.

    const body = $('rows');

    body.replaceChildren();

    const numbers = new Map();

    // Проверка повторяющихся номеров скважин.

    for (const { w } of all) {

        const key = String(w.number);

        numbers.set(

            key,

            (numbers.get(key) || 0) + 1
        );
    }

    // Одна строка = одна скважина.

    for (const { p, w } of visible) {

        const row = document.createElement('tr');

        function cell(value, cls) {

            const td = document.createElement('td');

            td.textContent = value ?? '—';

            if (cls) {

                td.className = cls;
            }

            row.append(td);

            return td;
        }

        // Номер скважины.

        const number = cell(w.number);

        number.title = p.name || p.id;

        if (

            numbers.get(String(w.number)) > 1

        ) {

            number.title +=

                ' · повтор номера на листе';
        }

        // Абсолютная отметка устья.

        cell(fmt(w.mouth));

        // Уровень подземных вод.

        cell(fmt(w.water));

        // Подошвы слоёв и литология.

        for (let i = 0; i < count; i++) {

            const layer = w.layers?.[i];

            const td = cell(

                layer ? '' : '—'
            );

            if (layer) {

                const button =

                    document.createElement('button');

                button.type = 'button';

                button.textContent =
                    fmt(layer.bottom);

                button.title =
                    `Источник: ${p.name || p.id}`;

                button.onclick = () => {

                    state.profile = p.id;

                    $('profile3').value = p.id;

                    trace(w, layer);
                };

                td.append(button);
            }

            const lithology = cell(

                cleanLithology(layer?.lithology),

                'lithology'
            );

            if (layer?.lithology) {

                lithology.title = layer.lithology;
            }
        }

        // Интервалы уранового оруднения.

        for (const [n, key] of [

            [hi, 'ore_high'],

            [lo, 'ore_low']

        ]) {

            for (let i = 0; i < n; i++) {

                cell(

                    fmt(w[key]?.[i]?.[0])
                );

                cell(

                    fmt(w[key]?.[i]?.[1])
                );
            }
        }

        if (legacy) {

            cell(w.ore_template?.[0]);

            cell(w.ore_template?.[1]);
        }

        body.append(row);
    }

    // Пустое состояние.

    $('nodata').hidden =
        visible.length > 0;

    $('nodata').textContent =
        state.data?.result
            ? 'Скважины не найдены.'
            : 'Пока здесь пусто';

    $('tablecount').textContent =

        `${visible.length} из ${all.length} скважин · ` +

        `${profiles().length} разрезов на листе`;


    // ==============================================
    // ПРЕДУПРЕЖДЕНИЯ О РАСПОЗНАВАНИИ
    // ==============================================

    const warnings = [];

    if (

        [...numbers.values()].some(

            n => n > 1
        )

    ) {

        warnings.push(

            'Есть повторяющиеся номера скважин. ' +

            'Все записи сохранены; требуется проверка.'
        );
    }

    const pending =
        state.data?.result?.pending?.length || 0;

    if (pending) {

        warnings.push(

            `Кандидатов с неполным OCR: ${pending}. ` +

            'Проверьте исходный лист.'
        );
    }

    if (

        all.some(

            ({ w }) =>
                !(w.layers || []).length
        )

    ) {

        warnings.push(

            'Есть скважины без распознанных слоёв.'
        );
    }

    if (

        all.some(

            ({ w }) =>
                w.layers?.[0]?.bottom > w.mouth
        )

    ) {

        warnings.push(

            'Есть подошвы выше устья: требуется проверка.'
        );
    }

    $('tablewarning').textContent =
        warnings.join(' ');

    $('tablewarning').hidden =
        !warnings.length;
}


// ==================================================
// ОТОБРАЖЕНИЕ ГРАНИЦ ПРОФИЛЕЙ
// ==================================================

function drawProfileBoxes() {

    const overlay = $('overlay');

    overlay.querySelectorAll('.profile-box')

        .forEach(el => el.remove());

    if (!showBoxes || !state.data) return;

    const ns = 'http://www.w3.org/2000/svg';

    const d = state.data.document;

    for (const p of profiles()) {

        const b = p.bbox;

        if (

            !Array.isArray(b) ||

            b.length !== 4 ||

            !b.every(Number.isFinite)

        ) {

            continue;
        }

        const [x1, y1, x2, y2] = b;

        if (

            x1 < 0 ||

            y1 < 0 ||

            x2 > d.width ||

            y2 > d.height ||

            x2 <= x1 ||

            y2 <= y1

        ) {

            continue;
        }

        const rect = document.createElementNS(

            ns,

            'rect'
        );

        const attrs = {

            class: 'profile-box',

            x: x1,

            y: y1,

            width: x2 - x1,

            height: y2 - y1,

            fill: 'none',

            stroke: '#638b8c',

            'stroke-width': 1.5,

            'stroke-dasharray': '6 4',

            'vector-effect': 'non-scaling-stroke',

            'pointer-events': 'none'
        };

        for (

            const [key, value] of Object.entries(attrs)

        ) {

            rect.setAttribute(key, value);
        }

        overlay.prepend(rect);
    }
}


// ==================================================
// ПЕРЕКЛЮЧЕНИЕ ВКЛАДОК
// ==================================================

function tab(name) {

    if (

        !['section', 'table', 'three'].includes(name)

    ) {

        return;
    }

    state.tab = name;

    if (name !== 'three') {

        ++modelRequest;
    }

    for (const pane of [

        'section',

        'table',

        'three'

    ]) {

        $(pane).hidden = pane !== name;
    }

    for (

        const button of
            document.querySelectorAll('nav button')

    ) {

        button.classList.toggle(

            'active',

            button.dataset.tab === name
        );
    }

    if (name === 'section') {

        requestAnimationFrame(fit);
    }

    if (name === 'table') {

        renderTable();
    }

    if (name === 'three') {

        render3d();
    }
}


// ==================================================
// МАСШТАБИРОВАНИЕ ИЗОБРАЖЕНИЯ
// ==================================================

function fit() {

    if (!state.data) return;

    const d = state.data.document;

    const view = $('viewport');

    if (

        !view.clientWidth ||

        !view.clientHeight ||

        !d.width ||

        !d.height

    ) {

        return;
    }

    const base = Math.min(

        (view.clientWidth - 34) / d.width,

        (view.clientHeight - 34) / d.height
    );

    const scale =

        Math.max(0.01, base) * state.zoom;

    $('imagewrap').style.width =

        d.width * scale + 'px';

    $('imagewrap').style.height =

        d.height * scale + 'px';

    $('zoom').textContent =

        Math.round(state.zoom * 100) + '%';
}


// ==================================================
// ПРОСЛЕЖИВАЕМОСТЬ РЕЗУЛЬТАТОВ
// ==================================================

function trace(well, layer) {

    state.selected = {

        w: well,

        l: layer
    };

    const source = layer.source;

    const root = $('trace');

    root.replaceChildren();

    const label = document.createElement('div');

    label.textContent =

        `Скважина ${well.number} · слой ${layer.id}`;

    const value = document.createElement('strong');

    value.textContent =

        fmt(layer.bottom) + ' м';

    const lithology = document.createElement('div');

    lithology.textContent =

        layer.lithology || 'Не определено';

    root.append(

        label,

        value,

        lithology
    );

    // Показываем формулу только при наличии
    // всех параметров и совпадении расчёта.

    if (

        source &&

        [

            source.mouth,

            source.mouth_pixel,

            source.bottom_pixel,

            source.scale_y

        ].every(Number.isFinite)

    ) {

        const calculated =

            source.mouth -

            (

                source.bottom_pixel -

                source.mouth_pixel

            ) * source.scale_y;

        if (

            Number.isFinite(layer.bottom) &&

            Math.abs(calculated - layer.bottom) <= 0.02

        ) {

            const code = document.createElement('code');

            code.textContent =

                `Z = ${fmt(source.mouth)} − ` +

                `(${source.bottom_pixel.toFixed(2)} − ` +

                `${source.mouth_pixel.toFixed(2)}) × ` +

                `${source.scale_y.toFixed(4)}\n` +

                `≈ ${fmt(calculated)} м`;

            root.append(code);
        }
    }

    const note = document.createElement('div');

    note.textContent =

        source?.note ||

        'Дополнительные сведения об источнике отсутствуют.';

    root.append(note);

    $('overlay').replaceChildren();

    drawProfileBoxes();

    $('tracedetails').open = true;

    tab('section');

    // Показываем точку на исходном изображении.

    if (

        Array.isArray(source?.point) &&

        source.point.length === 2 &&

        source.point.every(Number.isFinite)

    ) {

        const [x, y] = source.point;

        const d = state.data.document;

        const ns = 'http://www.w3.org/2000/svg';

        const r = Math.max(

            2,

            d.width * 0.012
        );

        const shapes = [

            [

                'circle',

                {

                    cx: x,

                    cy: y,

                    r,

                    fill: '#f6b959',

                    'fill-opacity': '0.3',

                    stroke: '#db4b35',

                    'stroke-width': r * 0.15,

                    'pointer-events': 'none'
                }
            ],

            [

                'path',

                {

                    d:

                        `M${x-r*2} ${y}h${r*4} ` +

                        `M${x} ${y-r*2}v${r*4}`,

                    stroke: '#db4b35',

                    'stroke-width': r * 0.13,

                    'pointer-events': 'none'
                }
            ]
        ];

        for (const [tag, attrs] of shapes) {

            const el = document.createElementNS(

                ns,

                tag
            );

            for (

                const [key, value] of Object.entries(attrs)

            ) {

                el.setAttribute(key, value);
            }

            $('overlay').append(el);
        }

        $('traceflag').textContent =

            source.kind === 'demo_estimate'

                ? 'Приблизительная точка'

                : 'Источник значения';

    } else {

        $('traceflag').textContent =

            'Нет координат источника';
    }
}


// ==================================================
// 3D-МОДЕЛЬ ЧЕРЕЗ PYTHON
// ==================================================

async function render3d() {

    const request = ++modelRequest;

    const profile = current();

    const uid = state.data?.document.id;

    const plot = $('plot');

    try {

        if (window.Plotly) {

            window.Plotly.purge(plot);
        }

        plot.replaceChildren();

        if (!profile || !uid) {

            $('coordnote').textContent =

                'Пока здесь пусто';

            return;
        }

        $('coordnote').textContent =

            'Построение модели…';

        if (!window.Plotly) {

            throw new Error(

                'Не найден файл assets/plotly.min.js'
            );
        }

        // Python формирует 3D-сцену.
        //
        // bridge.py -> scene.py
        // -> build_3d_model.py

        const scene = await api().get_model(

            uid,

            profile.id
        );

        // Защита от устаревших ответов.

        if (

            request !== modelRequest ||

            state.tab !== 'three' ||

            state.data?.document.id !== uid ||

            String(state.profile) !== String(profile.id)

        ) {

            return;
        }

        if (!scene || !Array.isArray(scene.data)) {

            throw new Error(

                scene?.message ||

                'Python вернул некорректную 3D-сцену'
            );
        }

        $('coordnote').textContent =

            scene.note ||

            'Пространственная модель скважин';

        if (!scene.data.length) {

            $('coordnote').textContent =

                'Нет данных для построения 3D-модели';

            return;
        }

        // Отображаем готовую модель.

        await window.Plotly.react(

            plot,

            scene.data,

            scene.layout || {},

            {

                responsive: true,

                displaylogo: false,

                scrollZoom: true
            }
        );

        if (

            request !== modelRequest ||

            state.tab !== 'three'

        ) {

            return;
        }

        // Удаляем старые обработчики.

        if (plot.removeAllListeners) {

            plot.removeAllListeners(

                'plotly_click'
            );
        }

        // При нажатии на слой показываем источник.

        if (typeof plot.on === 'function') {

            plot.on('plotly_click', event => {

                const ids =

                    event.points?.[0]?.customdata;

                if (

                    !Array.isArray(ids) ||

                    ids.length < 2

                ) {

                    return;
                }

                const well =

                    (profile.boreholes || []).find(

                        item =>

                            String(item.id) === String(ids[0])
                    );

                const layer =

                    well?.layers?.find(

                        item =>

                            String(item.id) === String(ids[1])
                    );

                if (layer) {

                    trace(well, layer);
                }
            });
        }

    } catch (e) {

        if (request === modelRequest) {

            const message =

                'Не удалось построить 3D: ' +

                (e.message || String(e));

            $('coordnote').textContent = message;

            log(message, true);
        }
    }
}


// ==================================================
// РУЧНАЯ ПОСТАНОВКА МЕТКИ
// ==================================================

function drawManualPoint(x, y) {

    if (!state.data) return;

    const overlay = $('overlay');

    const ns = 'http://www.w3.org/2000/svg';

    overlay.replaceChildren();

    drawProfileBoxes();

    state.selected = null;

    const circle = document.createElementNS(

        ns,

        'circle'
    );

    const radius = Math.max(

        2,

        state.data.document.width * 0.006
    );

    const attrs = {

        class: 'manual-point',

        cx: x,

        cy: y,

        r: radius,

        fill: '#f6b959',

        'fill-opacity': '0.3',

        stroke: '#db4b35',

        'stroke-width': '2',

        'vector-effect': 'non-scaling-stroke',

        'pointer-events': 'none'
    };

    for (

        const [key, value] of Object.entries(attrs)

    ) {

        circle.setAttribute(key, value);
    }

    overlay.appendChild(circle);

    $('trace').textContent =

        `Ручная метка: X=${x} px, Y=${y} px. ` +

        'Не изменяет результаты.';

    $('traceflag').textContent =

        'Ручная точка';

    $('tracedetails').open = true;

    log(

        `Ручная метка: X=${x}, Y=${y}`
    );
}


// ==================================================
// ИМПОРТ ИЗОБРАЖЕНИЙ
// ==================================================

async function importImages() {

    await run(async () => {

        log('Выбор изображений…');

        // Вызов системного диалога Windows.

        const result = await api().choose_files();

        if (!result) {

            throw new Error(

                'Python не вернул результат выбора файлов'
            );
        }

        const added = result.added || [];

        const errors = result.errors || [];

        for (const error of errors) {

            log(error, true);
        }

        if (added.length) {

            log(

                `Импортировано изображений: ${added.length}`
            );

            await openDocument(

                added[0].id
            );

        } else {

            await refresh();

            if (!errors.length) {

                log('Загрузка отменена');
            }
        }
    });
}


// ==================================================
// ЗАПУСК РЕАЛЬНОГО ПАЙПЛАЙНА
// ==================================================

async function recognize() {

    await run(async () => {

        const uid = state.data?.document.id;

        if (!uid) {

            throw new Error(

                'Сначала загрузите изображение'
            );
        }

        const button = $('process');

        button.textContent =

            'Распознавание…';

        button.setAttribute(

            'aria-busy',

            'true'
        );

        $('status').textContent =

            'Обработка';

        log(

            'Распознавание запущено. Выполняется анализ изображения.'
        );

        try {

            // Вызов Python.
            //
            // Bridge.process()
            // -> process_document()
            // -> PipelineRecognizer
            // -> recognition/pipeline.py

            const result = await api().process(uid);

            if (!result?.ok) {

                throw new Error(

                    result?.message ||

                    'Пайплайн не вернул результат'
                );
            }

            // Загружаем результаты из SQLite.

            await openDocument(uid);

            log('Обработка завершена');

        } catch (e) {

            $('status').textContent =

                'Ошибка';

            log(

                'Ошибка распознавания: ' +

                (e.message || String(e)),

                true
            );

        } finally {

            button.textContent =

                'Распознать';

            button.removeAttribute(

                'aria-busy'
            );
        }
    });
}


// ==================================================
// ЭКСПОРТ В XLSX
// ==================================================

async function exportResults() {

    await run(async () => {

        const uid = state.data?.document.id;

        if (!uid || !state.data?.result) {

            throw new Error(

                'Нет результатов для экспорта'
            );
        }

        const path = await api().export(uid);

        if (path) {

            log('Сохранено: ' + path);

        } else {

            log('Экспорт отменён');
        }
    });
}


// ==================================================
// СОХРАНЕНИЕ НАСТРОЕК ДОКУМЕНТА
// ==================================================

async function saveMetadata(event) {

    event.preventDefault();

    await run(async () => {

        if (!state.data) return;

        const metadata = {

            ...state.data.metadata,

            ...Object.fromEntries(

                new FormData($('metadata'))
            )
        };

        const id = state.data.document.id;

        await api().save_metadata(

            id,

            metadata
        );

        const updated =

            await api().get_document(id);

        if (state.data?.document.id !== id) {

            return;
        }

        state.data.metadata =

            updated.metadata;

        $('title').textContent =

            state.data.metadata?.title?.trim() ||

            state.data.document.name;

        log('Параметры сохранены');

        $('settingsdialog').close();
    });
}


// ==================================================
// ОБРАБОТЧИКИ СОБЫТИЙ ИНТЕРФЕЙСА
// ==================================================

function bindEvents() {

    // Основные кнопки.

    $('import').onclick = importImages;

    $('process').onclick = recognize;

    $('export').onclick = exportResults;

    // Настройки.

    $('settings').onclick = () => {

        $('settingsdialog').showModal();
    };

    $('closesettings').onclick = () => {

        $('settingsdialog').close();
    };

    // Сохранение метаданных.

    $('metadata').onsubmit = saveMetadata;

    // Информация о локальном хранилище.

    $('storage').onclick = () => {

        run(async () => {

            $('storagepath').textContent =

                await api().storage_info();
        });
    };

    // Переключение вкладок.

    for (

        const button of
            document.querySelectorAll('nav button')

    ) {

        button.onclick = () => {

            tab(button.dataset.tab);
        };
    }

    // Увеличение изображения.

    $('plus').onclick = () => {

        state.zoom = Math.min(

            12,

            state.zoom * 1.25
        );

        fit();
    };

    // Уменьшение изображения.

    $('minus').onclick = () => {

        state.zoom = Math.max(

            0.4,

            state.zoom / 1.25
        );

        fit();
    };

    // Вписывание в рабочую область.

    $('fit').onclick = () => {

        state.zoom = 1;

        fit();
    };

    // Масштабирование через Ctrl + колесо.

    $('viewport').addEventListener(

        'wheel',

        event => {

            if (!event.ctrlKey || !state.data) {

                return;
            }

            event.preventDefault();

            state.zoom = Math.max(

                0.4,

                Math.min(

                    12,

                    state.zoom *

                    (

                        event.deltaY < 0

                            ? 1.15

                            : 1 / 1.15
                    )
                )
            );

            fit();
        },

        {

            passive: false
        }
    );

    // Повторное масштабирование
    // при изменении размера окна.

    window.addEventListener(

        'resize',

        fit
    );

    // После загрузки изображения.

    $('source').addEventListener(

        'load',

        fit
    );

    // Открытие и закрытие журнала.

    $('journal').onclick = () => {

        const panel = $('journalpanel');

        panel.hidden = !panel.hidden;

        $('journal').setAttribute(

            'aria-expanded',

            String(!panel.hidden)
        );
    };

    // Отображение границ профилей.

    $('boxes').onclick = () => {

        showBoxes = !showBoxes;

        $('boxes').setAttribute(

            'aria-pressed',

            String(showBoxes)
        );

        drawProfileBoxes();
    };

    // Ручная постановка метки.

    $('imagewrap').addEventListener(

        'click',

        event => {

            if (!state.data || state.busy) {

                return;
            }

            const overlay = $('overlay');

            const matrix = overlay.getScreenCTM();

            if (!matrix) return;

            const point = overlay.createSVGPoint();

            point.x = event.clientX;

            point.y = event.clientY;

            const local = point.matrixTransform(

                matrix.inverse()
            );

            const d = state.data.document;

            if (

                local.x < 0 ||

                local.y < 0 ||

                local.x >= d.width ||

                local.y >= d.height

            ) {

                return;
            }

            drawManualPoint(

                Math.min(

                    d.width - 1,

                    Math.round(local.x)
                ),

                Math.min(

                    d.height - 1,

                    Math.round(local.y)
                )
            );
        }
    );
}


// ==================================================
// ПРОВЕРКА HTML-ЭЛЕМЕНТОВ
// ==================================================

function validateInterface() {

    const required = [

        'import',

        'process',

        'export',

        'settings',

        'doccount',

        'docs',

        'title',

        'subtitle',

        'mode',

        'np',

        'nw',

        'nl',

        'status',

        'section',

        'table',

        'three',

        'dimensions',

        'minus',

        'plus',

        'fit',

        'zoom',

        'boxes',

        'viewport',

        'empty',

        'imagewrap',

        'source',

        'overlay',

        'traceflag',

        'tracedetails',

        'trace',

        'tablecount',

        'profile',

        'columns',

        'rows',

        'nodata',

        'tablewarning',

        'profile3',

        'plot',

        'coordnote',

        'message',

        'journal',

        'journalpanel',

        'log',

        'settingsdialog',

        'closesettings',

        'metadata',

        'save',

        'storage',

        'storagepath'
    ];

    const missing = required.filter(

        id => !$(id)
    );

    if (missing.length) {

        throw new Error(

            'В index.html отсутствуют элементы: ' +

            missing.join(', ')
        );
    }
}


// ==================================================
// ИНИЦИАЛИЗАЦИЯ PYTHON API
// ==================================================

async function init() {

    if (ready) return;

    if (!window.pywebview?.api) {

        return;
    }

    ready = true;

    log('Python API подключён');

    await run(async () => {

        const docs = (

            await api().list_documents()

        ).filter(d => !d.demo);

        if (docs.length) {

            await openDocument(

                docs[0].id
            );

        } else {

            await refresh();

            state.data = null;

            $('empty').hidden = false;

            $('imagewrap').hidden = true;

            metrics();

            fillProfiles();

            renderTable();

            tab('section');
        }

        log(

            'Система готова к работе'
        );
    });
}


// ==================================================
// ОБРАБОТКА НЕПРЕДВИДЕННЫХ ОШИБОК JAVASCRIPT
// ==================================================

window.addEventListener(

    'error',

    event => {

        const message =

            event.message ||

            'Неизвестная ошибка JavaScript';

        console.error(message);

        if ($('message') && $('log')) {

            log(

                'Ошибка интерфейса: ' + message,

                true
            );
        }
    }
);


window.addEventListener(

    'unhandledrejection',

    event => {

        const message =

            event.reason?.message ||

            String(event.reason);

        console.error(message);

        if ($('message') && $('log')) {

            log(

                'Ошибка операции: ' + message,

                true
            );
        }
    }
);


// ==================================================
// ЗАПУСК ПОЛЬЗОВАТЕЛЬСКОГО ИНТЕРФЕЙСА
// ==================================================

function bootstrap() {

    try {

        validateInterface();

        bindEvents();

        controls();

        $('nodata').textContent =

            'Пока здесь пусто';

        // Ожидаем подключения Python.

        window.addEventListener(

            'pywebviewready',

            init
        );

        if (window.pywebview?.api) {

            init();

        } else {

            log(

                'Ожидание подключения Python API…'
            );
        }

    } catch (e) {

        console.error(e);

        if ($('message')) {

            $('message').textContent =

                'Ошибка запуска интерфейса: ' +

                (e.message || String(e));
        }
    }
}


// ==================================================
// ТОЧКА ВХОДА JAVASCRIPT
// ==================================================

if (document.readyState === 'loading') {

    document.addEventListener(

        'DOMContentLoaded',

        bootstrap,

        {

            once: true
        }
    );

} else {

    bootstrap();
}
