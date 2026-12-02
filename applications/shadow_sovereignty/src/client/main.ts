import { api } from "./api.js";
import { mount } from "./app.js";
import { messageOf } from "./editor.js";
import { WorldModel } from "./model.js";
import { failed, finished, picturesOrTimeout, report, STAGE, worldProgress } from "./startup.js";

/** Start-up: ask the server for its state (it has already refused to start without the real SLAI Spatial Agent), load the world, show the application.
 *  The page's start-up screen (``startup/loader.js``) shows each real stage and leaves when the atlas has its map pictures. */
async function start(): Promise<void> {
  try {
    report("Connecting to SLAI's Spatial Agent ...", STAGE.agent);
    const boot = await api.bootstrap();
    report("Loading the world ...", STAGE.world);
    const model = await WorldModel.load((done, total) => report("Loading the world ...", worldProgress(done, total)));
    report("Preparing the atlas ...", STAGE.atlas);
    const app = mount(boot, model);
    report("Loading the map pictures ...", STAGE.pictures);
    await picturesOrTimeout(app.pictures, 30000);                 // the atlas is usable without them; a very slow disk must not hold it back
    report("Ready", STAGE.done);
    finished();
  } catch (error) {
    failed(messageOf(error));
  }
}

void start();
