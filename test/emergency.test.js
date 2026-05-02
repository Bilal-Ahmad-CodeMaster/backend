import { expect } from "chai";
import request from "supertest";

import app from "../server.js";

describe("Emergency API Tests", () => {
  it("should return instant guidance for a known cached emergency", async () => {
    const res = await request(app)
      .post("/api/emergency")
      .send({ transcript: "choking" });

    expect(res.status).to.equal(200);
    expect(res.body.source).to.equal("cache");
  });

  it("should detect severity and trigger RAG for complex situations", async () => {
    const res = await request(app)
      .post("/api/emergency")
      .send({ transcript: "someone fell from a height and is bleeding" });

    expect(res.status).to.equal(200);
    expect(res.body).to.have.property("severity");
    expect(res.body).to.have.property("guidance");
  });
});
