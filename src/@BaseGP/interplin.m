function out = interplin(obj, query, pos, vel)
    % linear interpolation of the velocity field at the query points, 
    % given the velocity field at the positions pos
    % Input:
    %   query       (3,Q)   spatial coordinates of Q query points
    %   pos         [3,P]   spatial coordinates of P points 
    %   vel         [3,P]   velocity sampled at each of P points
    % Output:
    %   out, a structure containing the following fields:
    arguments
        obj         (1,1)       BaseGP
        query       (3,:)       double {mustBeReal}
        pos         (3,:)       double {mustBeReal}
        vel         (3,:)       double {mustBeReal} 
    end
    P                   = size(pos,2);
    Q                   = size(query,2);
    assert(size(vel,2) == P, 'size(vel) should be (3,%d)', P);

    %% initialise output
    out                 = struct();
    out.position        = query;
    out.velocity        = nan(size(query));
    out.uncertainty     = nan(size(query));
    out.vel_noise       = zeros(size(pos)); % estimated noise in input
    out.vel_noise_var   = 0;  % variance of error in input
    out.outlier         = false(1,P); % flag indicating outliers
    out.ensemble        = struct(); % empty struct for now

    %% compute linear interpolation of velocity field at query points
    % using scatteredInterpolant for linear interpolation
    F                   = scatteredInterpolant(pos(1,:)', pos(2,:)', pos(3,:)', vel', 'linear', 'nearest');
    out.velocity        = F(query(1,:), query(2,:), query(3,:))';
end