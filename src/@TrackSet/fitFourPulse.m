function fitFourPulse(obj)
    % fitFourPulse()
    % computes the velocity and acceleration of tracks using second order polynomial fit for four-pulse data

    % create a stencil for the polynomial fit
    t               = obj.tracks(1).t;
    t0              = mean(t);
    [Xstencil, Vstencil, Astencil] = ppstencil(t, t0, 2);
    
    % check all track lengths are 4
    tlen            = [obj.tracks.length];
    assert(all(tlen == 4), 'All tracks must have length 4 for four-pulse data.');

    % compute the velocity and acceleration using the stencils
    pos             = cat(3, obj.tracks.pos);
    obj.position    = {sum(pos .* reshape(Xstencil, 1, 1, 4), 3)};
    obj.velocity    = {sum(pos .* reshape(Vstencil, 1, 1, 4), 3)};
    obj.acceleration= {sum(pos .* reshape(Astencil, 1, 1, 4), 3)};
    obj.time        = t0;

    % store stencil
    obj.Xstencil    = Xstencil;
    obj.Vstencil    = Vstencil;
    obj.Astencil    = Astencil;
end