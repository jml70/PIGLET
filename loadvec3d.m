function vec = readvec3d(fname)
    imx = readimx(fname);
    vec = create3DVec(imx.Frames{1});
end