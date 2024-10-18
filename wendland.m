function [w, dwdr] = wendland(r, radius)
    arguments
        r       
        radius (1,1) {mustBePositive} = 1
    end
    % normalise
    r = r/radius;
    w = (4*r.^2+1).*max(0,1-r.^2).^4;
    if nargout < 2
       return;
    end
    dwdr = 40*r.^3.*min(0, r.^2 - 1).^3;
    dwdr = dwdr/radius;% normalise derivative
end