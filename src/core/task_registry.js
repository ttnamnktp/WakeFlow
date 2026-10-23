/** Plugins are independent modules, each with {type,title,defaultConfig,mount(ctx)}.
 * mount(ctx) returns a cleanup function (or a promise of one).
 */
export class TaskRegistry {
  #plugins = new Map();
  register(plugin) {
    if (!plugin || typeof plugin.type !== 'string' || typeof plugin.mount !== 'function') {
      throw new TypeError('Task plugin needs type and mount(ctx)');
    }
    if (this.#plugins.has(plugin.type)) throw new Error(`Duplicate task: ${plugin.type}`);
    this.#plugins.set(plugin.type, plugin);
    return this;
  }
  get(type) {
    const plugin = this.#plugins.get(type);
    if (!plugin) throw new Error(`Unknown task: ${type}`);
    return plugin;
  }
  list() { return Array.from(this.#plugins.values()); }
}
