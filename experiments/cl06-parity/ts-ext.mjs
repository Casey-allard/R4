import { registerHooks } from 'node:module';
registerHooks({ resolve(spec, ctx, next) {
  try { return next(spec, ctx); } catch (e) {
    if ((spec.startsWith('.') || spec.startsWith('/')) && !/\.[cm]?[jt]s$/.test(spec)) return next(spec + '.ts', ctx);
    throw e; } } });
