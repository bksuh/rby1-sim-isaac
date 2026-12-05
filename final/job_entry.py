"""Per-job entry point, including in an already running older dev server."""
import importlib
import importlib.util
import traceback

import job_control


def run(bench, job):
    from omni.ext._impl.stat_cache import reset_stat_cache
    reset_stat_cache()
    importlib.invalidate_caches()
    ctx = job_control.RunContext(job)
    with job_control.activate(ctx):
        ctx.set_state('running')
        ctx.record(f'JOB {ctx.job_id} seed={job.get("seed")} module={job["_target_module"]}')
        try:
            ctx.check()  # A queued cancellation never initializes/moves the robot.
            if job.get('_target_type') == 'policy':
                import dev_run
                importlib.reload(dev_run)
                dev_run.prepare(job['_out'],job['seed'],job.get('calibrate',False),job.get('test',False))
                ctx.check()
                dev_run.reset(bench,job['seed'],job.get('only'),job.get('test',False))
                result = dev_run.run(bench,job['_target_module'],job['steps'],job['_out'])
            else:
                spec = importlib.util.spec_from_file_location('controlled_job',job['_target_module'])
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                ctx.check()
                result = str(module.run(bench,job))
            if not ctx.live_messages:
                ctx.record(result)
            ctx.record('JOB COMPLETED '+ctx.job_id)
            ctx.set_state('completed')
            return result
        except job_control.JobCancelled:
            message = f'CANCELLED {ctx.job_id}; partial log: {ctx.folder / "progress.log"}'
            ctx.record(message)
            ctx.set_state('cancelled')
            return message
        except Exception:
            error = traceback.format_exc()
            ctx.record(error)
            ctx.set_state('failed')
            return error
