import math
import multiprocessing as mp
import psutil
import numpy as np
import pandas as pd
import plotly.colors
import plotly.graph_objects as go
from plotly.io import to_json
from plotly.offline import get_plotlyjs_version
from plotly.subplots import make_subplots
from scipy.spatial import ConvexHull, QhullError
from itertools import combinations
from html import escape
from pathlib import Path
from urllib.parse import quote

from msd_parallel import TRACK_MSD_SLOPE

colors = plotly.colors.qualitative.Plotly

MEMORY_SAFETY_THRESHOLD = 0.75


def get_category_color_map(cats_or_objs):
    cats_or_objs = [str(cat) for cat in cats_or_objs if pd.notnull(cat)]
    cats_or_objs = sorted(set(cats_or_objs))
    return {cat: colors[i % len(colors)] for i, cat in enumerate(cats_or_objs)}


def estimate_track_processing_memory(df, df_sum, num_batches):
    mem_info = psutil.virtual_memory()
    available_gb = mem_info.available / (1024 ** 3)

    df_size_gb = df.memory_usage(deep=True).sum() / (1024 ** 3)
    df_sum_size_gb = df_sum.memory_usage(deep=True).sum() / (1024 ** 3)
    input_size_gb = df_size_gb + df_sum_size_gb

    total_rows = len(df)
    num_objects = df['Object ID'].nunique()
    avg_points_per_object = total_rows / num_objects if num_objects > 0 else 0

    bytes_per_track = avg_points_per_object * 150
    estimated_output_bytes = num_objects * bytes_per_track
    estimated_output_gb = estimated_output_bytes / (1024 ** 3)

    if estimated_output_gb < 0.1:
        peak_multiplier = 5.5
    elif estimated_output_gb < 1.0:
        peak_multiplier = 5.0
    else:
        peak_multiplier = 4.5

    estimated_peak_gb = (input_size_gb + estimated_output_gb) * peak_multiplier

    use_multiprocessing = estimated_peak_gb <= (available_gb * MEMORY_SAFETY_THRESHOLD)

    return {
        'input_size_gb': input_size_gb,
        'estimated_output_gb': estimated_output_gb,
        'estimated_peak_gb': estimated_peak_gb,
        'available_gb': available_gb,
        'total_gb': mem_info.total / (1024 ** 3),
        'use_multiprocessing': use_multiprocessing,
        'num_objects': num_objects,
        'num_batches': num_batches,
        'total_rows': total_rows
    }


def estimate_pca_processing_memory(df_pca):
    mem_info = psutil.virtual_memory()
    available_gb = mem_info.available / (1024 ** 3)

    df_size_gb = df_pca.memory_usage(deep=True).sum() / (1024 ** 3)

    estimated_peak_gb = df_size_gb * 6.5

    use_multiprocessing = estimated_peak_gb <= (available_gb * MEMORY_SAFETY_THRESHOLD)

    return {
        'input_size_gb': df_size_gb,
        'estimated_peak_gb': estimated_peak_gb,
        'available_gb': available_gb,
        'use_multiprocessing': use_multiprocessing
    }


def process_object_track_batch(batch_args):
    results = []
    df_batch, df_sum_batch, twodim_mode = batch_args

    for obj_id in df_batch['Object ID'].unique():
        obj_data = df_batch[df_batch['Object ID'] == obj_id]
        cat_row = df_sum_batch[df_sum_batch['Object ID'] == obj_id]

        if cat_row.empty:
            continue

        cat = cat_row.iloc[0]['Category']

        time_data = [f'Time point {x} Category {cat}' for x in obj_data['Time']]
        x_data = list(obj_data.iloc[:, 2])
        y_data = list(obj_data.iloc[:, 3])

        if not x_data or not y_data:
            continue

        x_start, y_start = x_data[0], y_data[0]
        x_zeroed = [x - x_start for x in x_data]
        y_zeroed = [y - y_start for y in y_data]

        if not twodim_mode:
            z_data = list(obj_data.iloc[:, 4])
            if not z_data:
                continue
            z_start = z_data[0]
            z_zeroed = [z - z_start for z in z_data]
        else:
            z_data = None
            z_zeroed = None

        results.append({
            'object_id': obj_id,
            'category': cat,
            'time_data': time_data,
            'x_data': x_data,
            'y_data': y_data,
            'z_data': z_data,
            'x_zeroed': x_zeroed,
            'y_zeroed': y_zeroed,
            'z_zeroed': z_zeroed
        })

    return results


def tracks_plots(df_segments, df_sum, save_file, twodim_mode, color_map=None):
    if df_segments is None or df_segments.empty or 'Object ID' not in df_segments or len(df_segments.columns) < 4:
        return None, None

    df = df_segments.assign(**{'Object ID': df_segments['Object ID'].astype(int)})
    if df_sum is None or 'Category' not in df_sum:
        df = df.assign(Category='0')
    else:
        labels = df_sum[['Object ID', 'Category']].astype({'Object ID': int, 'Category': str})
        df = df.merge(labels, on='Object ID', how='inner')

    coord_cols = list(df_segments.columns[2:4 if twodim_mode else 5])
    n_axes = 2 if twodim_mode else 3
    df = df.sort_values(['Object ID', df_segments.columns[1]])
    tracks_by_category = {}
    raw_min, raw_max = np.full(n_axes, np.inf), np.full(n_axes, -np.inf)
    zero_min, zero_max = raw_min.copy(), raw_max.copy()

    for obj_id, obj_data in df.groupby('Object ID', sort=False):
        if len(obj_data) < 2:
            continue
        coords = obj_data[coord_cols].to_numpy(dtype=float)
        if coords.shape[1] < n_axes:
            coords = np.column_stack((coords, np.zeros(len(coords))))
        category = str(obj_data['Category'].iloc[0])
        tracks_by_category.setdefault(category, []).append({'id': int(obj_id), 'xyz': coords.T.tolist()})
        if not twodim_mode:
            lowest, highest = np.fmin.reduce(coords, axis=0), np.fmax.reduce(coords, axis=0)
            raw_min, raw_max = np.fmin(raw_min, lowest), np.fmax(raw_max, highest)
            zero_min = np.fmin(zero_min, lowest - coords[0])
            zero_max = np.fmax(zero_max, highest - coords[0])

    if not tracks_by_category:
        return None, None

    categories = sorted(tracks_by_category)
    if color_map is None:
        color_map = get_category_color_map(categories)
    data_dict = {
        'groups': [{'category': cat, 'color': color_map.get(cat, 'black'), 'tracks': tracks_by_category[cat]}
                   for cat in categories],
        'is_2d': twodim_mode,
    }

    plot_type = 'xy' if twodim_mode else 'scene'
    fig = make_subplots(rows=1, cols=2, subplot_titles=('Raw Tracks', 'Zeroed Tracks'),
                        specs=[[{'type': plot_type}, {'type': plot_type}]], horizontal_spacing=0.05)
    fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=40, b=0), paper_bgcolor='white',
                      plot_bgcolor='white', uirevision='keep')
    if twodim_mode:
        fig.update_xaxes(title='X', showgrid=True, zeroline=True)
        fig.update_yaxes(title='Y', showgrid=True, zeroline=True)
    else:
        for name, low, high in [('scene', raw_min, raw_max), ('scene2', zero_min, zero_max)]:
            finite = np.isfinite(low) & np.isfinite(high)
            low, high = np.where(finite, low, 0), np.where(finite, high, 0)
            half_span = (float(np.max(high - low)) or 1.0) / 2.0
            centers = (low + high) / 2.0
            axes = {
                f'{label.lower()}axis': dict(title=label, range=[center - half_span, center + half_span])
                for label, center in zip('XYZ', centers)
            }
            fig.update_layout({name: dict(aspectmode='cube', **axes)})

    data_json = json_dumps_safe(data_dict).replace('</', '<\\/')
    layout_json = json_dumps_safe(fig.to_dict()['layout'])
    external_js_file = None
    if len(data_json) > 10 * 1024 * 1024:
        external_js_file = f'{save_file}_Figures_Tracks_data.js'
        data_load_script = f'<script src="{quote(Path(external_js_file).name)}"></script>'
    else:
        data_load_script = f'<script>window.TRACK_DATA = {data_json};</script>'

    objs_html = ''.join(f'''
      <div class="category-filter-group" style="background-color: {group['color']}33; border-left: 4px solid {group['color']};">
        <div class="category-header">
          <label class="category-checkbox-label">
            <input type="checkbox" class="category-master-checkbox" checked />
            <strong>Category {escape(group['category'])} ({len(group['tracks'])} objects)</strong>
          </label>
          <button class="toggle-btn" aria-label="Show objects in category {escape(group['category'])}" aria-expanded="false">▼</button>
        </div>
        <div class="objects-container" hidden>
          <div class="search-container"><input type="text" class="object-search" placeholder="Search by object ID" /></div>
          <div class="object-controls">
            <button class="mini-btn" data-selection="all">All</button>
            <button class="mini-btn" data-selection="none">None</button>
            <button class="mini-btn" data-selection="invert">Invert</button>
          </div>
          <div class="objects-list"></div>
        </div>
      </div>''' for group in data_dict['groups'])

    title = escape(save_file)
    html = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title} Tracks</title>
  <script src="https://cdn.plot.ly/plotly-2.30.1.min.js" charset="utf-8"></script>
  <style>
    body {{ margin: 0; padding: 0; background: white; font-family: sans-serif; display: flex; flex-direction: column; height: 100vh; }}
    #controls {{ background: #fafafa; border-bottom: 2px solid #ddd; padding: 12px; overflow-y: auto; flex-shrink: 0; }}
    #resizer {{ height: 6px; background: #ddd; cursor: ns-resize; flex-shrink: 0; }}
    #resizer:hover {{ background: #bbb; }}
    #plot {{ flex: 1; width: 100vw; min-height: 300px; }}
    .section {{ margin-bottom: 12px; padding: 8px; background: white; border: 1px solid #ddd; border-radius: 4px; }}
    .section-title {{ font-weight: bold; margin-bottom: 6px; color: #333; }}
    .btn {{ margin-right: 8px; padding: 6px 12px; border: 1px solid #bbb; border-radius: 4px; background: #eee; cursor: pointer; font-size: 13px; }}
    .btn:hover {{ background: #ddd; }}
    .category-filter-group {{ margin-bottom: 12px; padding: 8px; border: 1px solid #ddd; border-radius: 4px; display: inline-block; min-width: fit-content; max-width: 100%; }}
    .category-header {{ display: flex; justify-content: space-between; align-items: center; }}
    .category-checkbox-label {{ margin: 0; font-weight: bold; white-space: nowrap; }}
    .toggle-btn {{ background: #4CAF50; color: white; border: none; border-radius: 4px; padding: 4px 8px; cursor: pointer; flex-shrink: 0; margin-left: 8px; }}
    .objects-container {{ margin-top: 8px; }}
    .search-container {{ margin-bottom: 8px; }}
    .object-search {{ width: calc(100% - 16px); max-width: 100%; padding: 8px; border: 1px solid #ccc; border-radius: 4px; box-sizing: border-box; }}
    .object-controls {{ margin-bottom: 8px; }}
    .mini-btn {{ padding: 4px 8px; border: 1px solid #bbb; border-radius: 4px; background: #eee; cursor: pointer; font-size: 12px; margin-right: 4px; }}
    .mini-btn:hover {{ background: #ddd; }}
    .objects-list {{ max-height: 150px; overflow-y: auto; }}
    .object-item {{ display: flex; align-items: center; padding: 4px 0; }}
    .object-item[hidden] {{ display: none; }}
    .object-item input {{ margin-right: 8px; }}
  </style>
</head>
<body>
  <div id="controls">
    <div class="section">
      <div class="section-title">Filter by Category or Object</div>
      <div id="global-selection">
        <button class="btn" data-selection="all">Select All</button>
        <button class="btn" data-selection="none">Select None</button>
        <button class="btn" data-selection="invert">Invert</button>
      </div>
      <div style="margin-top: 8px; max-height: none; overflow-y: visible;">{objs_html}</div>
    </div>
  </div>

  <div id="resizer"></div>

  <div id="plot"></div>

  {data_load_script}

  <script>
    const data = window.TRACK_DATA;
    const plot = document.getElementById('plot');
    const controls = document.getElementById('controls');
    const resizer = document.getElementById('resizer');
    const layout = {layout_json};
    const config = {{responsive: true, displaylogo: false, scrollZoom: true}};
    let plotReady = false;
    let resizing = false;

    resizer.addEventListener('mousedown', () => {{
      resizing = true;
      document.body.style.cursor = 'ns-resize';
      document.body.style.userSelect = 'none';
    }});
    document.addEventListener('mousemove', event => {{
      if (resizing && event.clientY > 100 && event.clientY < window.innerHeight - 300) {{
        controls.style.height = controls.style.maxHeight = event.clientY + 'px';
      }}
    }});
    document.addEventListener('mouseup', () => {{
      if (!resizing) return;
      resizing = false;
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
      if (plotReady) Plotly.Plots.resize(plot);
    }});

    if (!data || !window.Plotly) {{
      plot.textContent = 'The track data or Plotly library could not be loaded.';
    }} else {{
      initializeTracks();
    }}

    function initializeTracks() {{
      const groups = data.groups;
      const keys = data.is_2d ? ['x', 'y'] : ['x', 'y', 'z'];
      const dirty = new Set();
      let updating = false;

      function coordinates(group) {{
        const raw = {{x: [], y: []}}, zeroed = {{x: [], y: []}};
        if (!data.is_2d) {{
          raw.z = [];
          zeroed.z = [];
        }}
        for (const track of group.tracks) {{
          if (!track.selected) continue;
          track.xyz.forEach((column, i) => {{
            const key = keys[i];
            const origin = column[0];
            for (const value of column) {{
              raw[key].push(value);
              zeroed[key].push(value - origin);
            }}
            // Gaps keep separate tracks from being joined inside a category trace.
            raw[key].push(null);
            zeroed[key].push(null);
          }});
        }}
        return [raw, zeroed];
      }}

      function queueUpdate() {{
        if (!plotReady || updating || !dirty.size) return;
        updating = true;
        requestAnimationFrame(async () => {{
          const indices = [];
          const update = {{x: [], y: []}};
          if (!data.is_2d) update.z = [];
          for (const index of dirty) {{
            const pair = coordinates(groups[index]);
            pair.forEach((coords, j) => {{
              indices.push(index * 2 + j);
              for (const key of Object.keys(update)) update[key].push(coords[key]);
            }});
          }}
          dirty.clear();
          try {{
            await Plotly.restyle(plot, update, indices);
          }} catch (error) {{
            console.error('Could not update the track plot', error);
          }} finally {{
            updating = false;
            queueUpdate();
          }}
        }});
      }}

      function syncMaster(group) {{
        const selected = group.tracks.filter(track => track.selected).length;
        group.master.checked = selected === group.tracks.length;
        group.master.indeterminate = selected > 0 && selected < group.tracks.length;
      }}

      function setSelection(group, mode) {{
        for (const track of group.tracks) {{
          const selected = mode === 'invert' ? !track.selected : mode === 'all';
          if (track.selected !== selected) dirty.add(group.index);
          track.selected = selected;
          if (track.checkbox) track.checkbox.checked = selected;
        }}
        syncMaster(group);
      }}

      const controlsByCategory = controls.querySelectorAll('.category-filter-group');
      groups.forEach((group, index) => {{
        group.index = index;
        group.tracks.forEach(track => track.selected = true);
        const element = controlsByCategory[index];
        group.master = element.querySelector('.category-master-checkbox');
        group.master.addEventListener('change', () => {{
          setSelection(group, group.master.checked ? 'all' : 'none');
          queueUpdate();
        }});

        const container = element.querySelector('.objects-container');
        const list = element.querySelector('.objects-list');
        const toggle = element.querySelector('.toggle-btn');
        toggle.addEventListener('click', () => {{
          if (!list.firstChild) {{
            const fragment = document.createDocumentFragment();
            for (const track of group.tracks) {{
              const row = document.createElement('label');
              row.className = 'object-item';
              row.dataset.objectId = track.id;
              const checkbox = document.createElement('input');
              checkbox.type = 'checkbox';
              checkbox.className = 'obj-checkbox';
              checkbox.dataset.object = track.id;
              checkbox.checked = track.selected;
              checkbox.addEventListener('change', () => {{
                track.selected = checkbox.checked;
                dirty.add(index);
                syncMaster(group);
                queueUpdate();
              }});
              track.checkbox = checkbox;
              row.append(checkbox, ' Object ' + track.id);
              fragment.append(row);
            }}
            list.append(fragment);
          }}
          container.hidden = !container.hidden;
          toggle.textContent = container.hidden ? '▼' : '▲';
          toggle.setAttribute('aria-expanded', String(!container.hidden));
          if (plotReady) Plotly.Plots.resize(plot);
        }});
        element.querySelector('.object-search').addEventListener('input', event => {{
          const term = event.target.value.trim().toLowerCase();
          for (const item of list.children) item.hidden = !item.textContent.toLowerCase().includes(term);
        }});
        element.querySelector('.object-controls').addEventListener('click', event => {{
          if (!event.target.dataset.selection) return;
          setSelection(group, event.target.dataset.selection);
          queueUpdate();
        }});
      }});

      document.getElementById('global-selection').addEventListener('click', event => {{
        if (!event.target.dataset.selection) return;
        groups.forEach(group => setSelection(group, event.target.dataset.selection));
        queueUpdate();
      }});

      requestAnimationFrame(() => {{
        // Keep the 2D viewer usable on systems where the browser disables WebGL.
        const gl = data.is_2d ? document.createElement('canvas').getContext('webgl') : null;
        const traceType = data.is_2d ? (gl ? 'scattergl' : 'scatter') : 'scatter3d';
        gl?.getExtension('WEBGL_lose_context')?.loseContext();
        const traces = groups.flatMap(group => coordinates(group).map((coords, i) => ({{
          ...coords,
          type: traceType,
          ...(data.is_2d ? {{xaxis: i ? 'x2' : 'x', yaxis: i ? 'y2' : 'y'}} : {{scene: i ? 'scene2' : 'scene'}}),
          mode: 'lines', line: {{color: group.color, width: 2}}, connectgaps: false,
          name: 'Cat ' + group.category, showlegend: false, hoverinfo: 'skip'
        }})));
        dirty.clear();
        Plotly.newPlot(plot, traces, layout, config).then(() => {{
          plotReady = true;
          queueUpdate();
        }}).catch(error => {{
          plot.textContent = 'The track plot could not be rendered.';
          console.error(error);
        }});
      }});
    }}
  </script>
</body>
</html>
"""
    if external_js_file:
        return html, (external_js_file, f'window.TRACK_DATA = {data_json};')
    return html, None


def json_dumps_safe(obj):
    import json
    class NpEncoder(json.JSONEncoder):
        def default(self, o):
            try:
                import numpy as _np
                if isinstance(o, (_np.integer,)):
                    return int(o)
                if isinstance(o, (_np.floating,)):
                    return float(o)
                if isinstance(o, (_np.ndarray,)):
                    return o.tolist()
            except Exception:
                pass
            return super().default(o)

    return json.dumps(obj, cls=NpEncoder, separators=(',', ':'))


def summary_figures(df, fit_stats, color_map=None):
    columns = [col for col in df.columns if col not in ('Object ID', 'Category')]
    categories = sorted(df['Category'].dropna().unique())
    if color_map is None:
        color_map = get_category_color_map(categories)

    category_msd_slope = 'Category MSD Log-Log Slope'
    msd_columns = [col for col in ('Maximum MSD', TRACK_MSD_SLOPE) if col in columns]
    msd_start = min((columns.index(col) for col in msd_columns), default=len(columns))
    columns = [col for col in columns if col not in msd_columns]
    if fit_stats is not None:
        msd_columns.append(category_msd_slope)
    columns[msd_start:msd_start] = msd_columns

    n_plots = len(columns)
    subplot_titles = columns
    n_cols = 4
    n_rows = math.ceil(n_plots / n_cols)
    fig = make_subplots(
        rows=n_rows, cols=n_cols, subplot_titles=subplot_titles,
        vertical_spacing=0.05, horizontal_spacing=0.05
    )

    for i, col in enumerate(columns):
        row, col_idx = divmod(i, n_cols)

        if col == category_msd_slope:
            y_error_tops = []

            for cat in categories:
                stats = fit_stats.get(cat, {})
                slope = stats.get('slope', None)
                if slope is not None:
                    ci_high = stats.get('ci_high', 0) - stats.get('slope', 0)
                    y_error_tops.append(slope + ci_high)

            if y_error_tops:
                y_max = max(y_error_tops)
                y_padding = y_max * 0.1
                y_range = [0, y_max + y_padding]
            else:
                y_range = [0, None]

            for cat in categories:
                stats = fit_stats.get(cat, {})
                slope = stats.get('slope', None)
                ci_low = stats.get('slope', 0) - stats.get('ci_low', 0)
                ci_high = stats.get('ci_high', 0) - stats.get('slope', 0)
                fig.add_trace(
                    go.Scatter(
                        x=[str(cat)],
                        y=[slope],
                        mode='markers',
                        marker=dict(
                            color=color_map.get(cat, 'black'),
                            size=11,
                            line=dict(width=1, color=color_map.get(cat, 'black'))
                        ),
                        error_y=dict(
                            type='data',
                            symmetric=False,
                            array=[ci_high],
                            arrayminus=[ci_low],
                            thickness=1,
                            color='black',
                            width=8
                        ),
                        legendgroup=f'cat{cat}',
                        showlegend=False,
                        name=f'Cat {cat}'
                    ),
                    row=row + 1, col=col_idx + 1
                )
            fig.update_xaxes(
                type='category',
                range=[-0.5, len(categories) - 0.5],
                row=row + 1, col=col_idx + 1
            )
            fig.update_yaxes(
                title_text='Slope',
                range=y_range,
                row=row + 1, col=col_idx + 1
            )
        else:
            for cat in categories:
                df_cat = df[df['Category'] == cat]

                values = pd.to_numeric(
                    df_cat[col],
                    errors='coerce'
                ).replace([np.inf, -np.inf], np.nan).dropna()

                if values.empty:
                    continue

                fig.add_trace(
                    go.Violin(
                        x0=str(cat),
                        y=values,
                        marker_color=color_map.get(cat, 'black'),
                        legendgroup=f'cat{cat}',
                        showlegend=(i == 0),
                        scalegroup=f'{col}',
                        scalemode='count',
                        width=0.8,
                        box_visible=True,
                        name=f'Cat {cat}'
                    ),
                    row=row + 1,
                    col=col_idx + 1
                )

            fig.update_xaxes(
                type='category',
                row=row + 1,
                col=col_idx + 1
            )

            if col == 'Helix Fit Score':
                fig.update_yaxes(
                    range=[0, 1],
                    title_text='Score',
                    row=row + 1,
                    col=col_idx + 1
                )

            if col == TRACK_MSD_SLOPE:
                fig.update_yaxes(
                    range=[0, None],
                    row=row + 1,
                    col=col_idx + 1
                )

    fig.update_layout(
        violinmode='group',
        plot_bgcolor='white',
        title={'text': 'Summary Features', 'x': 0.5, 'font': {'size': 28}},
        height=400 * n_rows,
        autosize=True
    )
    return [fig]


def pca_3d_subplot(args):
    i, pc_triple, df_pca, color_map = args
    x, y, z = pc_triple
    categories = sorted(df_pca['Category'].dropna().unique(), key=lambda x: str(x))

    traces = []
    for cat in categories:
        df_cat = df_pca[df_pca['Category'] == cat]
        trace = go.Scatter3d(
            x=df_cat[x], y=df_cat[y], z=df_cat[z],
            mode='markers',
            marker=dict(color=color_map[cat], size=6),
            name=f'Cat {cat}',
            legendgroup=f'cat{cat}',
            showlegend=(i == 0)
        )
        traces.append(trace)

    scene_config = dict(
        xaxis_title=x,
        yaxis_title=y,
        zaxis_title=z,
        aspectmode='cube'
    )

    return (i, traces, scene_config, f'{x}, {y}, {z}')


def enclosing_outline_path(points, padding):
    if len(points) > 2:
        try:
            points = points[ConvexHull(points).vertices]
        except QhullError:
            # Collinear or coincident points are bounded by their extrema.
            axis = np.ptp(points, axis=0).argmax()
            points = points[[points[:, axis].argmin(), points[:, axis].argmax()]]

    # Buffer the hull outward to round the corners and keep edge points inside.
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    offsets = padding * np.column_stack((np.cos(angles), np.sin(angles)))
    buffered = (points[:, None] + offsets).reshape(-1, 2)
    outline = buffered[ConvexHull(buffered).vertices]
    return 'M ' + ' L '.join(f'{x},{y}' for x, y in outline) + ' Z'


def embedding_figures(scores, axes, color_map=None, *, distribution_axes=None):
    categories = sorted(scores['Category'].dropna().unique(), key=lambda x: str(x))
    if color_map is None:
        color_map = get_category_color_map(categories)

    # 1D violin plots
    violin_axes = axes if distribution_axes is None else distribution_axes
    violin_rows = math.ceil(len(violin_axes) / 2)
    violin_layout = {}
    if distribution_axes is not None:
        plot_height = 540 if violin_rows == 1 else 210 * violin_rows + 60 * (violin_rows - 1)
        violin_layout['vertical_spacing'] = 60 / plot_height
    fig_1d = make_subplots(rows=violin_rows, cols=min(2, len(violin_axes)),
                           subplot_titles=violin_axes, **violin_layout)
    if distribution_axes is not None:
        fig_1d.update_layout(height=plot_height + 180)
    for i, pc in enumerate(violin_axes):
        row, col = divmod(i, 2)
        for cat in categories:
            y = scores[scores['Category'] == cat][pc]
            fig_1d.add_trace(
                go.Violin(
                    y=y,
                    name=f'Cat {cat}',
                    line_color=color_map[str(cat)],
                    legendgroup=f'cat{cat}',
                    showlegend=(i == 0),
                    box_visible=True
                ),
                row=row + 1, col=col + 1
            )

    # 2D scatter plots
    axis_pairs = list(combinations(axes, 2))
    fig_2d = None
    category_hulls = []
    if axis_pairs:
        n_rows = math.ceil(len(axis_pairs) / 3)
        fig_2d = make_subplots(rows=n_rows, cols=min(3, len(axis_pairs)),
                               subplot_titles=[f'{x} vs {y}' for x, y in axis_pairs])
        fig_2d.update_layout(height=420 * n_rows + 90)
    dense = len(scores) >= 1000
    scatter = go.Scattergl if dense else go.Scatter
    for i, (x, y) in enumerate(axis_pairs):
        row, col = divmod(i, 3)
        x_axis = 'x' if i == 0 else f'x{i + 1}'
        bounds = scores[[x, y]].replace([np.inf, -np.inf], np.nan).agg(['min', 'max']).fillna(0)
        plot_span = (bounds.loc['max'] - bounds.loc['min']).max() or 1.0
        centers = bounds.mean()
        half_span = 0.54 * plot_span
        # Match the data spans and let Plotly shrink the domain to a square when resized.
        fig_2d.update_xaxes(title_text=x, range=[centers[x] - half_span, centers[x] + half_span],
                            constrain='domain', row=row + 1, col=col + 1)
        fig_2d.update_yaxes(title_text=y, range=[centers[y] - half_span, centers[y] + half_span],
                            constrain='domain', scaleanchor=x_axis, scaleratio=1, row=row + 1, col=col + 1)
        for cat in categories:
            df_cat = scores[scores['Category'] == cat]
            fig_2d.add_trace(
                scatter(
                    x=df_cat[x],
                    y=df_cat[y],
                    text=df_cat['Object ID'].astype(str),
                    hovertemplate='Object ID: %{text}<extra></extra>',
                    mode='markers',
                    marker=dict(color=color_map[str(cat)], size=4 if dense else 5, opacity=0.8),
                    name=f'Cat {cat}',
                    legendgroup=f'cat{cat}',
                    showlegend=(i == 0)
                ),
                row=row + 1, col=col + 1
            )
            if len(categories) > 1:
                points = df_cat[[x, y]].to_numpy(dtype=float)
                points = points[np.isfinite(points).all(axis=1)]
                if not len(points):
                    continue

                padding = 0.01 * plot_span
                color = color_map[str(cat)]
                full_path = enclosing_outline_path(points, padding)
                category_hulls.append(dict(trace=len(fig_2d.data) - 1, shape=len(fig_2d.layout.shapes),
                                           padding=padding))
                fig_2d.add_shape(type='path', path=full_path, line=dict(color=color, width=1),
                                 opacity=0.28, layer='below', row=row + 1, col=col + 1)

    if category_hulls:
        fig_2d.update_layout(meta=dict(category_hulls=category_hulls))

    # 3D scatter plots
    axis_triples = list(combinations(axes, 3))
    if not axis_triples:
        return fig_1d, fig_2d, None
    n_rows = math.ceil(len(axis_triples) / 2)
    fig_3d = make_subplots(
        rows=n_rows, cols=min(2, len(axis_triples)), specs=[[{'type': 'scene'}] * min(2, len(axis_triples))] * n_rows,
        subplot_titles=[f'{x}, {y}, {z}' for x, y, z in axis_triples],
        vertical_spacing=0.05, horizontal_spacing=0.05
    )
    fig_3d.update_layout(
        height=1000 * n_rows,
        width=None,
        autosize=True
    )
    for i, (x, y, z) in enumerate(axis_triples):
        row, col = divmod(i, 2)
        for cat in categories:
            df_cat = scores[scores['Category'] == cat]
            fig_3d.add_trace(
                go.Scatter3d(
                    x=df_cat[x], y=df_cat[y], z=df_cat[z],
                    text=df_cat['Object ID'].astype(str),
                    hovertemplate='Object ID: %{text}<extra></extra>',
                    mode='markers',
                    marker=dict(color=color_map[str(cat)], size=6),
                    name=f'Cat {cat}',
                    legendgroup=f'cat{cat}',
                    showlegend=(i == 0)
                ),
                row=row + 1, col=col + 1
            )
        scene_id = f'scene{1 + i}'
        fig_3d.update_layout({
            scene_id: dict(
                xaxis_title=x,
                yaxis_title=y,
                zaxis_title=z,
                aspectmode='cube'
            )
        })

    return fig_1d, fig_2d, fig_3d


def msd_graphs(df_msd, df_msd_loglogfits_long, color_map):
    fit_stats = {}
    for cat, rows in df_msd_loglogfits_long.groupby('Category'):
        metrics = rows.set_index('Statistic')['Value']
        fit_stats[str(cat)] = {
            'slope': metrics['Slope'], 'ci_low': metrics['Lower 95% CI'], 'ci_high': metrics['Upper 95% CI'],
            'r2': metrics['Fit R2'], 'max_tau': metrics['Fit Max. Tau'],
            'intercept': metrics.get('Fit Intercept', np.nan),
        }

    tau_cols = df_msd.columns.drop(['Object ID', 'Category'])
    tau = tau_cols.astype(float).to_numpy()
    keep = np.isfinite(tau) & (tau > 0)
    log_tau = np.log10(tau[keep])
    raw = df_msd[tau_cols[keep]].to_numpy(dtype=float)
    valid = np.isfinite(raw) & (raw > 0)
    log_msd = np.log10(raw, where=valid, out=np.full(raw.shape, np.nan))

    overview = go.Figure()
    category_figures = {}
    if valid.any():
        used_tau = valid.any(axis=0)
        x_range = [log_tau[used_tau].min(), log_tau[used_tau].max()]
        y_range = [np.nanmin(log_msd), np.nanmax(log_msd)]
    else:
        x_range = y_range = None

    for cat, indices in df_msd.groupby('Category', sort=True).indices.items():
        positions = indices[valid[indices].any(axis=1)]
        if not len(positions):
            continue
        cat = str(cat)
        values = log_msd[positions]
        present = valid[positions]
        count = present.sum(axis=0)
        columns = np.flatnonzero(count)
        columns = columns[np.argsort(log_tau[columns])]
        x = log_tau[columns]
        y = np.nansum(values, axis=0)[columns] / count[columns]

        stats = fit_stats.get(cat, {})
        slope = stats.get('slope', np.nan)
        max_tau = stats.get('max_tau', np.nan)
        color = color_map.get(cat, 'blue')
        overview.add_trace(go.Scatter(x=x, y=y, mode='lines', name=f'Category {cat}',
                                      line=dict(color=color, width=3)))
        fit_trace = None
        if np.isfinite(slope) and np.isfinite(max_tau) and max_tau > 0:
            log_max_tau = np.log10(max_tau)
            within_fit = (x < log_max_tau) | np.isclose(x, log_max_tau)
            fit_lags = x[within_fit]
            if len(fit_lags) >= 2:
                intercept = stats.get('intercept', np.nan)
                if not np.isfinite(intercept):
                    # Older workbooks report the slope and final lag, but lack the intercept.
                    intercept = np.mean(y[within_fit] - slope * fit_lags)
                endpoints = fit_lags[[0, -1]]
                fit_y = slope * endpoints + intercept
                fit_trace = dict(x=endpoints, y=fit_y, mode='lines')
                fit_range = f'{round(10 ** endpoints[0]):d}–{round(10 ** endpoints[-1]):d}'
                overview.add_trace(go.Scatter(**fit_trace, name=f'Linear fit (Cat {cat}, tau {fit_range})',
                                              line=dict(color=color, width=2, dash='dash')))
                y_range = [min(y_range[0], fit_y.min()), max(y_range[1], fit_y.max())]

        # Keep every positive MSD value, with a gap after each object's curve.
        mask = np.column_stack((present, np.ones(len(positions), dtype=bool)))
        curve_x = np.broadcast_to(np.append(log_tau, np.nan), mask.shape)[mask]
        curve_y = np.column_stack((values, np.full(len(positions), np.nan)))[mask]
        objects = df_msd['Object ID'].iloc[positions].to_numpy(dtype=np.int64)
        curve_ids = np.broadcast_to(objects[:, None], mask.shape)[mask]
        trace = go.Scattergl if len(curve_x) >= 10000 else go.Scatter
        fig = go.Figure(
            trace(x=curve_x, y=curve_y, customdata=curve_ids, mode='lines', connectgaps=False,
                  line=dict(color='lightgrey', width=1), showlegend=False,
                  hovertemplate='Object %{customdata}<br>log10(Tau): %{x}<br>log10(MSD): %{y}<extra></extra>'))
        if fit_trace is not None:
            fig.add_trace(trace(**fit_trace, line=dict(color='red', width=2, dash='dash'),
                                name=f'Linear fit (tau {fit_range})', legendrank=2))
        fig.add_trace(trace(x=x, y=y, mode='lines', line=dict(color='black', width=3),
                            name='Mean log(MSD)', legendrank=1))
        fig.add_annotation(
            xref='paper', yref='paper', x=0.05, y=0.95, showarrow=False, align='left',
            text=(f"Slope: {slope:.3f}<br>"
                  f"95% CI: {stats.get('ci_low', np.nan):.3f}, {stats.get('ci_high', np.nan):.3f}<br>"
                  f"R2: {stats.get('r2', np.nan):.3f}"),
            font=dict(size=14, color='red'), bgcolor='white',
        )
        category_figures[cat] = fig

    for fig, title in [(overview, 'Mean log(MSD) for All Categories'),
                       *((fig, f'Category {cat}') for cat, fig in category_figures.items())]:
        fig.update_layout(title=title, xaxis_title='log10(Tau)', yaxis_title='log10(MSD)',
                          template='simple_white', xaxis=dict(range=x_range), yaxis=dict(range=y_range))

    return overview, category_figures, fit_stats


def contacts_figures(df_contacts, df_contpercat, color_map=None):
    violin_metrics = [
        'Number of Contacts',
        'Total Time Spent in Contact',
        'Median Contact Duration'
    ]
    bar_metrics = [
        'Pct With Contact',
        'Pct With >=3 Contacts'
    ]
    subplot_titles = [
        'Number of Contacts',
        'Total Time Spent in Contact',
        'Median Contact Duration',
        'Pct With Contact',
        'Pct With >=3 Contacts'
    ]
    n_cols = 3
    n_rows = 2

    categories = sorted(df_contacts['Category'].dropna().unique())
    if color_map is None:
        color_map = get_category_color_map(categories)

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=subplot_titles,
        vertical_spacing=0.2, horizontal_spacing=0.05
    )

    # Violin plots (object-level, grouped by category)
    for i, col in enumerate(violin_metrics):
        row, col_idx = divmod(i, n_cols)
        for j, cat in enumerate(categories):
            df_cat = df_contacts[df_contacts['Category'] == cat]
            fig.add_trace(
                go.Violin(
                    x0=str(cat),
                    y=df_cat[col],
                    marker_color=color_map.get(cat, 'black'),
                    legendgroup=f'cat{cat}',
                    showlegend=(i == 0),
                    scalegroup=col,
                    scalemode='count',
                    width=0.8,
                    box_visible=True,
                    name=f'Cat {cat}',
                    line_color=color_map.get(cat, 'black'),
                    meanline_visible=True
                ),
                row=row + 1, col=col_idx + 1
            )
        fig.update_xaxes(type='category', row=row + 1, col=col_idx + 1)

    # Bar plots (category-level)
    for i, col in enumerate(bar_metrics, start=3):
        row, col_idx = divmod(i, n_cols)
        for j, cat in enumerate(categories):
            y = df_contpercat[df_contpercat['Category'] == cat][col]
            fig.add_trace(
                go.Bar(
                    x=[str(cat)],
                    y=y,
                    marker_color=color_map.get(cat, 'black'),
                    name=f'Cat {cat}',
                    legendgroup=f'cat{cat}',
                    showlegend=False,
                    width=0.5
                ),
                row=row + 1, col=col_idx + 1
            )
        fig.update_xaxes(type='category', row=row + 1, col=col_idx + 1)

    fig.update_xaxes(visible=False, row=2, col=3)
    fig.update_yaxes(visible=False, row=2, col=3)

    fig.update_layout(
        violinmode='group',
        barmode='group',
        plot_bgcolor='white',
        title={'text': 'Contacts', 'x': 0.5, 'font': {'size': 28}},
        height=400 * n_rows,
        autosize=True,
        legend_title_text='Category'
    )
    return [fig]


def write_figure_report(filename, panels, *, resizable_biplots=False, component_data=None):
    if not resizable_biplots and len(panels) == 1 and not any(trace.type == 'scattergl' for trace in panels[0][1].data):
        panels[0][1].write_html(filename, include_plotlyjs='cdn', config={'responsive': True})
        return

    with open(filename, 'w', encoding='utf-8') as report:
        report.write(f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(Path(filename).stem)}</title>
<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>
<style>
body {{font-family: sans-serif; margin: 12px;}}
summary {{padding: 8px; background: #f3f3f3; cursor: pointer; font-weight: 600;}}
.figure-panel {{margin-bottom: 8px;}}
.plot {{width: 100%; min-height: 450px;}}
.plot-size {{display: flex; align-items: center; gap: 8px; padding: 8px;}}
.plot-selection {{display: flex; align-items: center; flex-wrap: wrap; gap: 8px; padding: 0 8px 8px;}}
.selected-ids {{margin: 0 8px 8px;}}
.plot-viewport .plot {{min-height: 0;}}
.component-selector {{display: flex; align-items: center; flex-wrap: wrap; gap: 8px; padding: 8px;}}
</style></head><body>
''')
        if component_data is not None:
            payload = json_dumps_safe(component_data).replace('</', '<\\/')
            report.write(f'<script id="embedding-components" type="application/json">{payload}</script>')
        for index, (label, fig) in enumerate(panels):
            open_attr = ' open' if index == 0 else ''
            report.write(f'<details class="figure-panel"{open_attr}><summary>{escape(label)}</summary>')
            if component_data is not None and label in ('2D scatter plots', '3D scatter plots'):
                report.write('<form class="component-selector">')
                for axis_index, axis in enumerate('XY' if label.startswith('2D') else 'XYZ'):
                    report.write(f'<label>{axis} <select>')
                    for choice, component in enumerate(component_data['axes']):
                        selected = ' selected' if axis_index == choice else ''
                        report.write(f'<option{selected}>{escape(component)}</option>')
                    report.write('</select></label>')
                report.write('<button type="submit" disabled>Plot selected axes</button>'
                             '<button type="button" class="default-grid" hidden>Show default grid</button>'
                             '<span role="status"></span></form>')
            report.write('<div class="default-plot">')
            if resizable_biplots and index == 0:
                report.write('<label class="plot-size">Plot size '
                             '<input type="range" min="50" max="200" step="10" value="100" disabled>'
                             '<output>100%</output></label>')
                if fig.layout.meta and fig.layout.meta.get('category_hulls'):
                    report.write('<label class="plot-size core-coverage">Core coverage '
                                 '<input type="range" min="50" max="100" value="99" disabled>'
                                 '<output>99%</output></label>')
                report.write('<div class="plot-selection"><button type="button" disabled>Copy selected Object IDs</button>'
                             '<span role="status">Use Lasso Select or Box Select in the plot toolbar.</span></div>'
                             '<textarea class="selected-ids" aria-label="Selected Object IDs" rows="5" readonly hidden>'
                             '</textarea><div class="plot-viewport"><div class="plot"></div></div>')
            else:
                report.write('<div class="plot"></div>')
            report.write('</div><div class="custom-plot" hidden></div><script type="application/json">')
            report.write(to_json(fig).replace('</', '<\\/'))
            report.write('</script></details>\n')
        report.write('''<script>
let webglAvailable;
function resizeBiplots(plot, slider, subplotCount) {
    const viewport = plot.parentElement;
    let lastSize;
    function resize() {
        const width = viewport.clientWidth;
        if (!width) return;
        const {l, r, t, b} = plot._fullLayout._size;
        const size = [width, slider.value, l, r, t, b].join();
        if (size === lastSize) return;
        lastSize = size;

        const usableWidth = Math.max(1, width - l - r);
        const columnGap = 68, rowGap = 76;
        const columnsFor = side => Math.min(subplotCount, 3,
            Math.max(1, Math.floor((usableWidth + columnGap) / (side + columnGap))));
        const normalColumns = columnsFor(260);
        const normalSide = Math.min(400, (usableWidth - (normalColumns - 1) * columnGap) / normalColumns);
        const factor = slider.valueAsNumber / 100;
        const side = Math.max(1, Math.round(factor <= 1 ? normalSide * factor :
            normalSide + (usableWidth - normalSide) * (factor - 1)));
        const columns = columnsFor(side);
        const rows = Math.ceil(subplotCount / columns);
        const usableHeight = rows * side + (rows - 1) * rowGap;
        const changes = {width, height: usableHeight + t + b};
        for (let i = 0; i < subplotCount; i++) {
            const row = Math.floor(i / columns), col = i % columns;
            const rowColumns = Math.min(columns, subplotCount - row * columns);
            const rowWidth = rowColumns * side + (rowColumns - 1) * columnGap;
            const left = (usableWidth - rowWidth) / 2 + col * (side + columnGap);
            const top = usableHeight - row * (side + rowGap);
            const suffix = i ? i + 1 : '';
            changes['xaxis' + suffix + '.domain'] = [left / usableWidth, (left + side) / usableWidth];
            changes['yaxis' + suffix + '.domain'] = [(top - side) / usableHeight, top / usableHeight];
            changes['annotations[' + i + '].x'] = (left + side / 2) / usableWidth;
            changes['annotations[' + i + '].y'] = top / usableHeight;
        }
        Plotly.relayout(plot, changes);
    }
    slider.addEventListener('change', resize);
    const observer = new ResizeObserver(resize);
    observer.observe(viewport);
    return () => observer.disconnect();
}

function convexHull(points) {
    const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const unique = sorted.filter((p, i) => !i || p[0] !== sorted[i - 1][0] || p[1] !== sorted[i - 1][1]);
    if (unique.length <= 2) return unique;

    function chain(vertices) {
        const hull = [];
        for (const p of vertices) {
            while (hull.length >= 2) {
                const a = hull[hull.length - 2], b = hull[hull.length - 1];
                if ((b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0])) break;
                hull.pop();
            }
            hull.push(p);
        }
        return hull.slice(0, -1);
    }

    return chain(unique).concat(chain(unique.reverse()));
}

function paddedHullPath(points, padding) {
    const vertices = convexHull(points);
    const padded = vertices.flatMap(([x, y]) => Array.from({length: 24}, (_, i) => {
        const angle = i * 2 * Math.PI / 24;
        return [x + Math.cos(angle) * padding, y + Math.sin(angle) * padding];
    }));
    return 'M ' + convexHull(padded).map(p => p.join(',')).join(' L ') + ' Z';
}

function enableCoreCoverage(panel, plot, hulls) {
    const slider = panel.querySelector('.core-coverage input');
    const value = panel.querySelector('.core-coverage output');
    function median(values) {
        values.sort((a, b) => a - b);
        const mid = Math.floor(values.length / 2);
        return (values[mid] + values[Math.floor((values.length - 1) / 2)]) / 2;
    }
    for (const hull of hulls) {
        const {x, y} = plot._fullData[hull.trace];
        const points = Array.from(x, (xi, i) => [xi, y[i]]).filter(p => p.every(Number.isFinite));
        const cx = median(points.map(p => p[0])), cy = median(points.map(p => p[1]));
        const distance = p => (p[0] - cx) ** 2 + (p[1] - cy) ** 2;
        hull.points = points.sort((a, b) => distance(a) - distance(b));
    }

    let updating = false;
    let pending = false;
    async function update() {
        if (updating) return;
        updating = true;
        try {
            while (pending) {
                pending = false;
                const coverage = slider.valueAsNumber;
                const changes = {};
                for (const hull of hulls) {
                    const full = plot.layout.shapes[hull.shape];
                    const retained = Math.ceil(hull.points.length * coverage / 100);
                    if (retained && retained !== hull.retained) {
                        const path = retained < hull.points.length ?
                            paddedHullPath(hull.points.slice(0, retained), hull.padding) : full.path;
                        changes['shapes[' + hull.coreShape + '].path'] = path;
                        hull.retained = retained;
                    }
                    // One legend item controls the category traces across all of the biplots.
                    const trace = plot.data[hull.trace];
                    const visible = trace.visible !== false && trace.visible !== 'legendonly';
                    for (const i of [hull.shape, hull.coreShape]) {
                        if (plot.layout.shapes[i].visible !== visible) changes['shapes[' + i + '].visible'] = visible;
                    }
                }
                if (Object.keys(changes).length) await Plotly.relayout(plot, changes);
            }
        } finally {
            updating = false;
        }
    }
    function scheduleUpdate() {
        pending = true;
        requestAnimationFrame(update);
    }
    slider.addEventListener('input', () => {
        value.value = slider.value + '%';
        scheduleUpdate();
    });
    plot.on('plotly_restyle', scheduleUpdate);
    slider.disabled = false;
    scheduleUpdate();
}

function enableSelectionCopy(panel, plot) {
    const button = panel.querySelector('.plot-selection button');
    const status = panel.querySelector('.plot-selection [role="status"]');
    const fallback = panel.querySelector('.selected-ids');
    let selected = [];

    function updateSelection(event) {
        const axes = event?.lassoPoints ?? event?.range ?? {};
        const ids = new Set();
        for (const point of event?.points ?? []) {
            const trace = plot.data[point.curveNumber];
            // Plotly also reports selections left on other biplots.
            if (!((trace.xaxis ?? 'x') in axes) || !((trace.yaxis ?? 'y') in axes)) continue;
            const id = trace.text?.[point.pointNumber];
            if (id != null) ids.add(id);
        }
        selected = [...ids];
        button.disabled = selected.length === 0;
        fallback.hidden = true;
        status.textContent = selected.length ? selected.length + ' selected' :
            'Use Lasso Select or Box Select in the plot toolbar.';
    }

    plot.on('plotly_selected', updateSelection);
    plot.on('plotly_deselect', () => updateSelection());
    updateSelection();
    button.addEventListener('click', async () => {
        const ids = selected;
        const text = ids.join('\\n');
        try {
            await navigator.clipboard.writeText(text);
            if (ids === selected) {
                status.textContent = 'Copied ' + ids.length + (ids.length === 1 ? ' Object ID.' : ' Object IDs.');
            }
        } catch (error) {
            if (ids !== selected) return;
            fallback.value = text;
            fallback.hidden = false;
            fallback.focus();
            fallback.select();
            status.textContent = 'Copy the highlighted IDs with Ctrl+C or Cmd+C.';
        }
    });
}

function addCoreShapes(layout, hulls) {
    for (const hull of hulls) {
        const full = layout.shapes[hull.shape];
        hull.coreShape = layout.shapes.length;
        layout.shapes.push({...full, line: {...full.line, width: 2}, opacity: 0.95});
    }
}

function configureBiplots(container, plot, figure, hulls) {
    const scale = container.querySelector('.plot-size input');
    const value = container.querySelector('.plot-size output');
    enableSelectionCopy(container, plot);
    if (hulls.length) enableCoreCoverage(container, plot, hulls);
    scale.addEventListener('input', () => { value.value = scale.value + '%'; });
    scale.disabled = false;
    return resizeBiplots(plot, scale, figure.layout.annotations.length);
}

function componentFigure(axes, groups, template) {
    const is3d = axes.length === 3;
    const [x, y, z] = axes;
    const data = groups.map(group => ({
        type: template.data[0].type, x: group.values[x], y: group.values[y],
        ...(is3d ? {z: group.values[z]} : {}),
        text: group.ids, hovertemplate: 'Object ID: %{text}<extra></extra>',
        mode: 'markers', marker: {...template.data[0].marker, color: group.color}, name: group.name
    }));
    const layout = {template: template.layout.template, height: is3d ? 1000 : 510, autosize: true};
    const hulls = [];
    if (is3d) {
        layout.scene = {aspectmode: 'cube', xaxis: {title: {text: x}},
                        yaxis: {title: {text: y}}, zaxis: {title: {text: z}}};
    } else {
        const bounds = axes.map(axis => {
            let low = Infinity, high = -Infinity;
            for (const group of groups) for (const value of group.values[axis]) {
                if (Number.isFinite(value)) {
                    low = Math.min(low, value);
                    high = Math.max(high, value);
                }
            }
            return low <= high ? [low, high] : [0, 0];
        });
        const span = Math.max(...bounds.map(([lo, hi]) => hi - lo)) || 1;
        const range = index => {
            const center = (bounds[index][0] + bounds[index][1]) / 2;
            return [center - 0.54 * span, center + 0.54 * span];
        };
        layout.xaxis = {title: {text: x}, range: range(0), constrain: 'domain'};
        layout.yaxis = {title: {text: y}, range: range(1), constrain: 'domain', scaleanchor: 'x', scaleratio: 1};
        layout.annotations = [{text: x + ' vs ' + y, x: 0.5, y: 1, xref: 'paper', yref: 'paper',
                               yanchor: 'bottom', showarrow: false}];
        layout.shapes = [];
        if (groups.length > 1) {
            const padding = span * 0.01;
            data.forEach((trace, index) => {
                const points = trace.x.map((xi, i) => [xi, trace.y[i]]).filter(p => p.every(Number.isFinite));
                if (!points.length) return;
                hulls.push({trace: index, shape: layout.shapes.length, padding});
                layout.shapes.push({type: 'path', path: paddedHullPath(points, padding), layer: 'below',
                                    line: {color: trace.marker.color, width: 1}, opacity: 0.28});
            });
        }
        addCoreShapes(layout, hulls);
    }
    return {data, layout, hulls};
}

let componentGroups;
function enableComponentSelector(panel, template, config) {
    const form = panel.querySelector('.component-selector');
    if (!form) return;
    const defaultView = panel.querySelector('.default-plot');
    const custom = panel.querySelector('.custom-plot');
    const reset = form.querySelector('.default-grid');
    const status = form.querySelector('[role="status"]');
    const submit = form.querySelector('[type="submit"]');
    let disconnectResize;
    form.addEventListener('submit', async event => {
        event.preventDefault();
        const axes = Array.from(form.querySelectorAll('select'), field => field.value);
        if (new Set(axes).size !== axes.length) {
            status.textContent = 'Choose different components for each axis.';
            return;
        }
        status.textContent = '';
        submit.disabled = true;
        reset.disabled = true;
        disconnectResize?.();
        const previous = custom.querySelector('.plot');
        if (previous) Plotly.purge(previous);
        custom.replaceChildren();
        defaultView.hidden = true;
        custom.hidden = false;
        try {
            componentGroups ??= JSON.parse(document.querySelector('#embedding-components').textContent).groups;
            const figure = componentFigure(axes, componentGroups, template);
            const plot = document.createElement('div');
            plot.className = 'plot';
            if (axes.length === 2) {
                for (const control of defaultView.querySelectorAll('.plot-size, .plot-selection, .selected-ids')) {
                    custom.append(control.cloneNode(true));
                }
                const viewport = document.createElement('div');
                viewport.className = 'plot-viewport';
                viewport.append(plot);
                custom.append(viewport);
            } else {
                custom.append(plot);
            }
            await Plotly.newPlot(plot, figure.data, figure.layout, config);
            if (axes.length === 2) disconnectResize = configureBiplots(custom, plot, figure, figure.hulls);
            reset.hidden = false;
        } catch (error) {
            custom.hidden = true;
            defaultView.hidden = false;
            reset.hidden = true;
            status.textContent = 'Could not plot the selected components.';
            console.error(error);
        } finally {
            submit.disabled = false;
            reset.disabled = false;
        }
    });
    reset.addEventListener('click', () => {
        const plot = custom.querySelector('.plot');
        disconnectResize?.();
        if (plot) Plotly.purge(plot);
        custom.replaceChildren();
        custom.hidden = true;
        defaultView.hidden = false;
        reset.hidden = true;
        status.textContent = '';
    });
    submit.disabled = false;
}

async function renderPanel(panel) {
    if (!panel.open || panel.dataset.rendered) return;
    panel.dataset.rendered = 'true';
    const data = panel.querySelector('script');
    const view = panel.querySelector('.default-plot');
    const plot = view.querySelector('.plot');
    try {
        const figure = JSON.parse(data.textContent);
        const hulls = view.querySelector('.core-coverage') ? figure.layout.meta.category_hulls : [];
        addCoreShapes(figure.layout, hulls);
        if (figure.data.some(trace => trace.type === 'scattergl')) {
            if (webglAvailable === undefined) {
                const gl = document.createElement('canvas').getContext('webgl');
                webglAvailable = Boolean(gl);
                gl?.getExtension('WEBGL_lose_context')?.loseContext();
            }
            if (!webglAvailable) {
                for (const trace of figure.data) {
                    if (trace.type === 'scattergl') trace.type = 'scatter';
                }
            }
        }
        const scale = view.querySelector('.plot-size input');
        const config = {responsive: !scale};
        if (scale) {
            config.displayModeBar = true;
            config.plotGlPixelRatio = 1;
        }
        await Plotly.newPlot(plot, figure.data, figure.layout, config);
        if (scale) configureBiplots(view, plot, figure, hulls);
        enableComponentSelector(panel, figure, config);
        data.remove();
    } catch (error) {
        delete panel.dataset.rendered;
        plot.textContent = 'This plot could not be rendered.';
        console.error(error);
    }
}
for (const panel of document.querySelectorAll('.figure-panel')) {
    panel.addEventListener('toggle', () => renderPanel(panel));
    if (panel.open) renderPanel(panel);
}
</script></body></html>
''')


def save_all_figures(df_sum, df_segments, df_pca, df_msd, df_msd_loglogfits, df_contacts, df_contpercat,
                     savefile, cat_provided, twodim_mode, df_umap=None, df_autoencoder=None, df_tsne=None):
    for df in [df_sum, df_segments, df_pca, df_umap, df_autoencoder, df_tsne, df_msd, df_contacts, df_contpercat]:
        if df is not None and not df.empty:
            if 'Object ID' in df.columns:
                df['Object ID'] = df['Object ID'].astype(int)
            if 'Category' in df.columns:
                df['Category'] = df['Category'].astype(str)

    df_msd_loglogfits_long = None
    if df_msd_loglogfits is not None:
        if df_msd_loglogfits.index.name is None:
            df_msd_loglogfits.index.name = 'Statistic'
        df_msd_loglogfits_long = df_msd_loglogfits.reset_index().melt(
            id_vars='Statistic', var_name='Category', value_name='Value'
        )

    categories = df_sum['Category'].unique()
    if len(categories) == 1:
        unique_objects = list(df_segments['Object ID'].unique())
        color_map = {obj: colors[i % len(colors)] for i, obj in enumerate(unique_objects)}
        color_by_object = True
    else:
        color_map = get_category_color_map(categories)
        color_by_object = False

    try:
        html3d_unified, external_js_data = tracks_plots(
            df_segments, df_sum, savefile, twodim_mode,
            color_map=get_category_color_map(categories)
        )
        if html3d_unified:
            with open(f'{savefile}_Figures_Tracks.html', 'w', encoding='utf-8') as f:
                f.write(html3d_unified)
            if external_js_data:
                js_filename, js_content = external_js_data
                with open(js_filename, 'w', encoding='utf-8') as f:
                    f.write(js_content)
    except Exception as e:
        print(f"Warning: Failed to generate tracks plots: {e}")
        pass

    embedding_colors = get_category_color_map(categories)
    for method, scores, prefix in [
        ('PCA', df_pca, 'PC'), ('UMAP', df_umap, 'UMAP'), ('Autoencoder', df_autoencoder, 'AE'),
        ('TSNE', df_tsne, 'TSNE')
    ]:
        if scores is None or scores.empty:
            continue
        axes = [column for column in scores if column.startswith(prefix)]
        violin, biplots, scatter_3d = embedding_figures(
            scores, axes[:4], color_map=embedding_colors,
            distribution_axes=axes
        )
        panels = [('2D scatter plots', biplots), ('Distributions', violin), ('3D scatter plots', scatter_3d)]
        groups = []
        for cat, group in scores.groupby('Category', sort=True):
            values = group[axes].replace([np.inf, -np.inf], np.nan)
            groups.append(dict(name=f'Cat {cat}', color=embedding_colors[str(cat)],
                               ids=group['Object ID'].astype(str).tolist(),
                               values=values.astype(object).where(values.notna(), None).to_dict('list')))
        write_figure_report(f'{savefile}_Figures_ML_{method}.html',
                            [(title, fig) for title, fig in panels if fig is not None],
                            resizable_biplots=biplots is not None, component_data=dict(axes=axes, groups=groups))

    if df_msd_loglogfits_long is not None:
        msd_fig_all, msd_category_figs, fit_stats = msd_graphs(df_msd, df_msd_loglogfits_long, color_map)
        if cat_provided:
            panels = [('All categories', msd_fig_all)]
            panels.extend((f'Category {cat}: individual MSD curves', fig) for cat, fig in msd_category_figs.items())
        else:
            panels = [('Individual MSD curves', next(iter(msd_category_figs.values()), msd_fig_all))]
        write_figure_report(f'{savefile}_Figures_MSD.html', panels)
        fit_stats_for_summary = fit_stats
    else:
        fit_stats_for_summary = None

    if df_contacts is not None and df_contpercat is not None and not df_contacts.empty and not df_contpercat.empty:
        panels = [('Contacts', fig) for fig in contacts_figures(df_contacts, df_contpercat, color_map=color_map)]
        write_figure_report(f'{savefile}_Figures_Contacts.html', panels)

    panels = [('Summary features', fig) for fig in summary_figures(df_sum, fit_stats_for_summary, color_map=color_map)]
    write_figure_report(f'{savefile}_Figures_Summary-Features.html', panels)

    return


if __name__ == '__main__':
    mp.set_start_method("spawn")
