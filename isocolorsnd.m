function nc = isocolorsnd(x,y,z,c,verts)
    x = permute(x, [2 1 3]);
    y = permute(y, [2 1 3]);
    z = permute(z, [2 1 3]);
    c = permute(c, [2 1 3]);
    nc = isocolors(x,y,z,c,verts);
end