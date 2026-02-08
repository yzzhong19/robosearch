"""
Flask web application for DROID dataset search engine
Server-side rendering with Jinja2 templates
"""
from flask import Flask, request, jsonify, render_template, redirect, url_for, flash, send_file, abort
from pathlib import Path
from uuid import uuid4

import config
from dataset_downloader import DroidDownloader
from metadata_indexer import MetadataIndexer
from search_engine import DroidSearchEngine
from dataset_exporter import DatasetExporter
from image_search_engine import ImageSearchEngine

# Initialize Flask app
app = Flask(__name__, template_folder='templates', static_folder='static')
app.secret_key = 'droid_search_engine_secret_key_change_in_production'

# Initialize components
downloader = DroidDownloader()
indexer = MetadataIndexer()
search_engine = DroidSearchEngine()
exporter = DatasetExporter()
image_search_engine = ImageSearchEngine()


@app.route('/')
def index():
    """Main page with search interface"""
    # Get system stats
    stats = get_system_stats()
    return render_template('index.html', stats=stats)


@app.route('/download')
def download_page():
    """Download management page"""
    status = downloader.get_status()
    is_available = downloader.is_dataset_available()
    return render_template('download.html', 
                         download_status=status, 
                         dataset_available=is_available)


@app.route('/exports')
def exports_page():
    """Exports management page"""
    exports = exporter.list_exports()
    return render_template('exports.html', exports=exports)


def get_system_stats():
    """Get system statistics"""
    download_status = downloader.get_status()
    index_stats = indexer.get_stats()
    exports = exporter.list_exports()
    
    image_index_count = 0
    if config.IMAGE_METADATA_FILE.exists():
        try:
            import json
            with open(config.IMAGE_METADATA_FILE, "r", encoding="utf-8") as f:
                image_index_count = len(json.load(f))
        except Exception:
            image_index_count = 0

    return {
        'dataset_status': download_status.get("status", "not_started"),
        'dataset_available': downloader.is_dataset_available(),
        'indexed_episodes': index_stats.get('num_episodes', 0),
        'indexed_images': image_index_count,
        'export_count': len(exports),
        'search_ready': search_engine.is_ready or index_stats.get('indexed', False)
    }


# Download endpoints
@app.route('/download/start', methods=['POST'])
def download_start():
    """Start dataset download"""
    mode = request.form.get('mode', 'sample')
    
    result = downloader.start_download(mode)
    
    if result.get('success'):
        flash(f'Download started successfully ({mode} mode)', 'success')
    else:
        flash(f'Download failed: {result.get("error")}', 'error')
    
    return redirect(url_for('download_page'))


# Index endpoints
@app.route('/index/build', methods=['POST'])
def index_build():
    """Build or rebuild search index"""
    force_rebuild = request.form.get('force_rebuild') == 'true'
    
    result = indexer.build_index(force_rebuild=force_rebuild)
    
    if result.get('success'):
        flash(f'Index built successfully with {result.get("num_episodes")} episodes', 'success')
    else:
        flash(f'Index build failed: {result.get("error")}', 'error')
    
    return redirect(url_for('index'))


@app.route('/index/build_images', methods=['POST'])
def index_build_images():
    """Build image embedding index."""
    force_rebuild = request.form.get('force_rebuild') == 'true'
    result = image_search_engine.build_index(force_rebuild=force_rebuild)
    if result.get('success'):
        flash(
            f'Image index built successfully with {result.get("num_images", 0)} images',
            'success'
        )
    else:
        flash(f'Image index build failed: {result.get("error")}', 'error')
    return redirect(url_for('index'))


# Search endpoints
@app.route('/search', methods=['GET'])
def search():
    """Search episodes by text query"""
    query = request.args.get('q', '').strip()
    action = request.args.get('action', '').strip()
    item = request.args.get('item', '').strip()
    scene = request.args.get('scene', '').strip()
    strict_mode = request.args.get('strict', 'true').lower() != 'false'
    limit = request.args.get('limit', config.DEFAULT_SEARCH_LIMIT, type=int)
    mode = request.args.get('mode', 'semantic')  # 'semantic' or 'random'
    
    stats = get_system_stats()
    results = []
    error = None
    
    if mode == 'random':
        # Load random episodes
        if not search_engine.is_ready:
            search_engine.initialize()
        results = search_engine.get_random_episodes(count=limit)
        query = "Random Episodes"
    
    elif query:
        # Initialize search engine if needed
        if not search_engine.is_ready:
            init_result = search_engine.initialize()
            if not init_result.get("success"):
                error = "Search engine not ready. Please build index first."
        
        if not error:
            if action or item or scene:
                results = search_engine.search_structured(
                    query=query,
                    action=action,
                    item=item,
                    scene=scene,
                    limit=limit,
                    strict=strict_mode
                )
            else:
                results = search_engine.search(query, limit=limit)
    elif action or item or scene:
        # Structured-only search when q is empty
        if not search_engine.is_ready:
            init_result = search_engine.initialize()
            if not init_result.get("success"):
                error = "Search engine not ready. Please build index first."

        if not error:
            results = search_engine.search_structured(
                query=query,
                action=action,
                item=item,
                scene=scene,
                limit=limit,
                strict=strict_mode
            )
    
    return render_template('search_results.html',
                         query=query,
                         action=action,
                         item=item,
                         scene=scene,
                         strict_mode=strict_mode,
                         results=results,
                         num_results=len(results),
                         stats=stats,
                         error=error)


@app.route('/api/search/random', methods=['GET'])
def search_random():
    """Get random episodes"""
    count = request.args.get('count', 10, type=int)
    
    if not search_engine.is_ready:
        search_engine.initialize()
    
    results = search_engine.get_random_episodes(count)
    
    return jsonify({
        "success": True,
        "num_results": len(results),
        "results": results
    })


@app.route('/api/search', methods=['GET'])
def api_search():
    """Structured search API endpoint."""
    query = request.args.get('q', '').strip()
    action = request.args.get('action', '').strip()
    item = request.args.get('item', '').strip()
    scene = request.args.get('scene', '').strip()
    strict_mode = request.args.get('strict', 'true').lower() != 'false'
    limit = request.args.get('limit', config.DEFAULT_SEARCH_LIMIT, type=int)

    if not any([query, action, item, scene]):
        return jsonify({
            "success": False,
            "error": "Provide at least one of q/action/item/scene"
        }), 400

    if not search_engine.is_ready:
        init_result = search_engine.initialize()
        if not init_result.get("success"):
            return jsonify({
                "success": False,
                "error": "Search engine not ready. Build index first."
            }), 503

    if action or item or scene:
        results = search_engine.search_structured(
            query=query,
            action=action,
            item=item,
            scene=scene,
            limit=limit,
            strict=strict_mode
        )
    else:
        results = search_engine.search(query, limit=limit)

    return jsonify({
        "success": True,
        "query": query,
        "action": action,
        "item": item,
        "scene": scene,
        "strict": strict_mode,
        "num_results": len(results),
        "results": results
    })


@app.route('/search/images', methods=['GET', 'POST'])
def search_images_page():
    """Image search UI (text-to-image and image-to-image)."""
    ui_default_limit = 3
    query = ''
    limit = ui_default_limit
    results = []
    error = None
    mode = 'text'

    if request.method == 'GET':
        query = request.args.get('q', '').strip()
        limit = request.args.get('limit', ui_default_limit, type=int)
        if query:
            results = image_search_engine.search_by_text(query, limit=limit)
            if not results:
                error = 'No image matches found.'
    else:
        limit = request.form.get('limit', config.IMAGE_SEARCH_LIMIT, type=int)
        uploaded = request.files.get('query_image')
        if not uploaded or not uploaded.filename:
            error = 'Please upload an image file.'
        else:
            mode = 'image'
            upload_name = f"{uuid4().hex}_{Path(uploaded.filename).name}"
            upload_path = config.IMAGE_UPLOAD_DIR / upload_name
            uploaded.save(upload_path)
            try:
                results = image_search_engine.search_by_image(upload_path, limit=limit)
            except Exception as exc:
                error = f'Image search failed: {exc}'

    return render_template(
        'image_search_results.html',
        query=query,
        results=results,
        error=error,
        mode=mode,
        num_results=len(results),
        limit=limit,
        stats=get_system_stats(),
    )


@app.route('/api/images/search', methods=['GET'])
def api_search_images():
    """Text-to-image search API."""
    query = request.args.get('q', '').strip()
    limit = request.args.get('limit', config.IMAGE_SEARCH_LIMIT, type=int)
    if not query:
        return jsonify({"success": False, "error": "Provide query parameter q"}), 400

    results = image_search_engine.search_by_text(query, limit=limit)
    return jsonify({
        "success": True,
        "query": query,
        "num_results": len(results),
        "results": results
    })


@app.route('/api/images/search_by_image', methods=['POST'])
def api_search_images_by_image():
    """Image-to-image search API."""
    limit = request.form.get('limit', config.IMAGE_SEARCH_LIMIT, type=int)
    uploaded = request.files.get('image')
    if not uploaded or not uploaded.filename:
        return jsonify({"success": False, "error": "Upload image file with form key 'image'"}), 400

    upload_name = f"{uuid4().hex}_{Path(uploaded.filename).name}"
    upload_path = config.IMAGE_UPLOAD_DIR / upload_name
    uploaded.save(upload_path)

    try:
        results = image_search_engine.search_by_image(upload_path, limit=limit)
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500

    return jsonify({
        "success": True,
        "num_results": len(results),
        "results": results
    })


@app.route('/media/<path:relative_path>', methods=['GET'])
def media_file(relative_path):
    """Serve files under data/ for image previews."""
    base = config.DATA_DIR.resolve()
    normalized = relative_path.lstrip("/")
    if normalized.startswith("data/"):
        normalized = normalized[len("data/") :]
    requested = (base / normalized).resolve()
    if not str(requested).startswith(str(base)):
        abort(403)
    if not requested.exists() or not requested.is_file():
        abort(404)
    return send_file(requested)


@app.route('/api/episode/<int:episode_id>', methods=['GET'])
def get_episode(episode_id):
    """Get specific episode by ID"""
    if not search_engine.is_ready:
        search_engine.initialize()
    
    episode = search_engine.get_episode_by_id(episode_id)
    
    if episode:
        return jsonify({
            "success": True,
            "episode": episode
        })
    else:
        return jsonify({
            "success": False,
            "error": f"Episode {episode_id} not found"
        }), 404


# Export endpoints
@app.route('/export/create', methods=['POST'])
def create_export():
    """Create dataset export with selected episodes"""
    episode_ids_str = request.form.get('episode_ids', '')
    export_name = request.form.get('export_name', '').strip() or None
    
    if not episode_ids_str:
        flash('No episodes selected for export', 'error')
        return redirect(url_for('exports_page'))
    
    # Parse episode IDs
    try:
        episode_ids = [int(x.strip()) for x in episode_ids_str.split(',') if x.strip()]
    except ValueError:
        flash('Invalid episode IDs format', 'error')
        return redirect(url_for('exports_page'))
    
    # Get metadata from indexer
    if not indexer.metadata_cache:
        indexer.load_index()
    
    result = exporter.create_export(
        episode_ids=episode_ids,
        export_name=export_name,
        metadata_list=indexer.metadata_cache
    )
    
    if result.get('success'):
        flash(f'Export created successfully: {result.get("export_name")}', 'success')
    else:
        flash(f'Export failed: {result.get("error")}', 'error')
    
    return redirect(url_for('exports_page'))


@app.route('/export/delete/<export_name>', methods=['POST'])
def delete_export_route(export_name):
    """Delete an export"""
    result = exporter.delete_export(export_name)
    
    if result.get('success'):
        flash(f'Export deleted: {export_name}', 'success')
    else:
        flash(f'Delete failed: {result.get("error")}', 'error')
    
    return redirect(url_for('exports_page'))


# Stats endpoint
@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get overall system statistics"""
    download_status = downloader.get_status()
    index_stats = indexer.get_stats()
    exports = exporter.list_exports()
    
    return jsonify({
        "download": {
            "status": download_status.get("status"),
            "dataset_available": downloader.is_dataset_available()
        },
        "index": index_stats,
        "exports": {
            "count": len(exports),
            "total_episodes": sum(e.get("num_episodes", 0) for e in exports)
        },
        "search_ready": search_engine.is_ready
    })


# Health check
@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "version": "1.0.0"
    })


def main():
    """Run the Flask development server"""
    print(f"Starting DROID Search Engine API on {config.API_HOST}:{config.API_PORT}")
    print(f"Open browser to: http://localhost:{config.API_PORT}")
    
    app.run(
        host=config.API_HOST,
        port=config.API_PORT,
        debug=config.DEBUG_MODE
    )


if __name__ == "__main__":
    main()
