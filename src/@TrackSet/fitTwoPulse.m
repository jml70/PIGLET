function fitTwoPulse(obj)
    % fitTwoPulse()
    % computes the velocity and acceleration of tracks using second order central finite differences for two-pulse data
    
    % check all track lengths are 2
    tlen            = [obj.tracks.length];
    assert(all(tlen == 2), 'All tracks must have length 2 for two-pulse data.');
    % compute the velocity using central finite differences
    t               = obj.tracks(1).t;
    t0              = mean(t);
    dt              = diff(t);
    pos             = cat(3, obj.tracks.pos);
    vel             = (pos(:,:,2) - pos(:,:,1)) / dt;
    pos             = (pos(:,:,1) + pos(:,:,2)) / 2; % average position
    acc             = zeros(size(vel)); % acceleration is not defined for two-pulse data
    % store the results
    obj.position    = {pos};
    obj.velocity    = {vel};
    obj.acceleration= {acc};
    obj.time        = t0;
    % store stencil
    obj.Xstencil    = [1/2 1/2];
    obj.Vstencil    = [1 -1]/dt;
    obj.Astencil    = [0 0];
end